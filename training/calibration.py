"""Driver-wise splitting, metrics and rejection-threshold calibration (numpy only).

Everything here is deliberately framework-free so it can be unit-tested without
TensorFlow, and so the thresholds are evaluated with the same ``gating.decide``
that the Flask app runs.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gating import GateConfig, decide  # noqa: E402

NUM_CLASSES = 10


# ----------------------------------------------------------------- splitting
def driver_split(subject_counts: dict, ratios=(0.6, 0.2, 0.2), seed: int = 0) -> dict:
    """Assign whole drivers to train/val/test so image shares track ``ratios``.

    Drivers are placed largest-first into whichever split is furthest below its
    target, so no driver ever appears in two splits.
    """
    names = ("train", "val", "test")
    if len(subject_counts) < 3:
        raise ValueError("Need at least 3 drivers for a train/val/test split.")
    total = float(sum(subject_counts.values()))
    targets = {n: r * total for n, r in zip(names, ratios)}
    rng = np.random.default_rng(seed)
    subjects = sorted(subject_counts)

    best, best_error = None, None
    for _ in range(300):  # random driver orders; keep the best-balanced one (still fully seed-determined)
        order = [subjects[i] for i in rng.permutation(len(subjects))]
        filled = {n: 0.0 for n in names}
        assignment = {}
        for subject in order:
            deficit = {n: (targets[n] - filled[n]) / targets[n] for n in names}
            chosen = max(deficit, key=deficit.get)
            assignment[subject] = chosen
            filled[chosen] += subject_counts[subject]
        if any(not any(v == n for v in assignment.values()) for n in names):
            continue
        error = sum(((filled[n] - targets[n]) / total) ** 2 for n in names)
        if best_error is None or error < best_error:
            best, best_error = assignment, error
    if best is None:
        raise ValueError("Could not give every split at least one driver; adjust ratios.")
    return best


# ------------------------------------------------------------------- metrics
def confusion_matrix(y_true, y_pred, k: int = NUM_CLASSES) -> np.ndarray:
    cm = np.zeros((k, k), dtype=np.int64)
    np.add.at(cm, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return cm


def classification_metrics(y_true, y_pred, k: int = NUM_CLASSES) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    cm = confusion_matrix(y_true, y_pred, k)
    tp = np.diag(cm).astype(float)
    precision = np.divide(tp, cm.sum(0), out=np.zeros(k), where=cm.sum(0) > 0)
    recall = np.divide(tp, cm.sum(1), out=np.zeros(k), where=cm.sum(1) > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(k), where=(precision + recall) > 0)
    return {
        "n": int(len(y_true)),
        "accuracy": float((y_true == y_pred).mean()) if len(y_true) else 0.0,
        "macro_f1": float(f1.mean()),
        "per_class": {
            f"c{i}": {"precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i]), "support": int(cm[i].sum())}
            for i in range(k)
        },
        "confusion_matrix": cm.tolist(),
    }


# --------------------------------------------------------------- calibration
@dataclass
class Scores:
    """Model outputs for one image set. ``labels`` is None for non-driver images."""
    probs: np.ndarray  # [N, 10]
    dist: np.ndarray  # [N] nearest-reference cosine distance
    labels: Optional[np.ndarray] = None

    def __len__(self):
        return len(self.probs)


def concat_scores(*sets: Optional[Scores]) -> Optional[Scores]:
    sets = [s for s in sets if s is not None and len(s)]
    if not sets:
        return None
    return Scores(
        np.concatenate([s.probs for s in sets]),
        np.concatenate([s.dist for s in sets]),
        np.concatenate([s.labels for s in sets]),
    )


def ood_threshold(sf_dist, real_dist=None, neg_dist=None, max_far=0.05, sf_quantile=0.99, real_quantile=0.95):
    """Pick the embedding-distance gate.

    Start from what valid photos look like (State Farm validation, plus real
    driver photos if supplied). If non-driver images are supplied, never let the
    gate admit more than ``max_far`` of them. Returns (threshold, explanation).
    """
    candidates = {"statefarm_val_quantile": float(np.quantile(sf_dist, sf_quantile))}
    if real_dist is not None and len(real_dist) >= 10:
        candidates["real_photo_quantile"] = float(np.quantile(real_dist, real_quantile))
    source = max(candidates, key=candidates.get)
    threshold = candidates[source]
    if neg_dist is not None and len(neg_dist) >= 20:
        neg_limit = float(np.quantile(neg_dist, max_far))
        candidates["negatives_far_limit"] = neg_limit
        if neg_limit < threshold:
            threshold, source = neg_limit, "negatives_far_limit"
    return float(threshold), {"candidates": candidates, "chosen": source}


def class_thresholds(probs, labels, target_precision=0.90, min_support=25, floor=0.30):
    """Smallest per-class confidence with >= target precision on >= min_support predictions."""
    grid = np.round(np.arange(floor, 0.9901, 0.01), 2)
    preds = probs.argmax(1)
    thresholds, report = {}, {}
    for k in range(NUM_CLASSES):
        sel = preds == k
        conf, ok = probs[sel, k], labels[sel] == k
        chosen = None
        for t in grid:
            keep = conf >= t
            if keep.sum() < min_support:
                break
            if ok[keep].mean() >= target_precision:
                chosen = float(t)
                break
        reliable = chosen is not None
        thresholds[k] = chosen if reliable else 0.99
        kept = conf >= thresholds[k]
        report[f"c{k}"] = {
            "threshold": thresholds[k],
            "reliable": reliable,
            "predicted": int(sel.sum()),
            "kept": int(kept.sum()),
            "precision_kept": float(ok[kept].mean()) if kept.any() else None,
        }
    return thresholds, report


def calibrate_thresholds(
    sf_val: Scores,
    real_cal: Optional[Scores] = None,
    neg_cal: Optional[Scores] = None,
    target_precision: float = 0.90,
    min_support: int = 25,
    max_far: float = 0.05,
):
    """Return (rejection_thresholds dict in the app's schema, calibration report)."""
    dist_threshold, ood_info = ood_threshold(
        sf_val.dist,
        None if real_cal is None else real_cal.dist,
        None if neg_cal is None else neg_cal.dist,
        max_far=max_far,
    )
    positives = concat_scores(sf_val, real_cal)
    inside = positives.dist <= dist_threshold
    per_class, class_report = class_thresholds(
        positives.probs[inside], positives.labels[inside], target_precision, min_support
    )
    preds = positives.probs.argmax(1)
    conf = positives.probs.max(1)
    top2 = np.sort(positives.probs, axis=1)[:, -2:]
    margin = top2[:, 1] - top2[:, 0]
    passes_class = np.array([conf[i] >= per_class[int(preds[i])] for i in range(len(preds))])
    correct = (preds == positives.labels) & inside & passes_class
    margin_threshold = float(np.clip(np.quantile(margin[correct], 0.05), 0.0, 0.25)) if correct.sum() >= 20 else 0.05
    settings = {
        "confidence_threshold": float(min(per_class.values())),
        "margin_threshold": margin_threshold,
        "embedding_distance_threshold": dist_threshold,
        "class_confidence_thresholds": {str(k): v for k, v in per_class.items()},
        "disabled_classes": [],
        "legacy_heuristics": False,
        "ensemble_weight_160": 0.0,
    }
    report = {
        "target_precision": target_precision,
        "min_support": min_support,
        "max_false_accept_rate_on_negatives": max_far,
        "ood": ood_info,
        "per_class": class_report,
        "low_reliability_classes": [k for k, v in class_report.items() if not v["reliable"]],
        "calibration_sets": {
            "statefarm_val": len(sf_val),
            "real_photos": 0 if real_cal is None else len(real_cal),
            "negatives": 0 if neg_cal is None else len(neg_cal),
        },
        "calibration_source": (
            "statefarm_val_only" if real_cal is None and neg_cal is None
            else "statefarm_val+" + "+".join(n for n, s in (("real_photos", real_cal), ("negatives", neg_cal)) if s is not None)
        ),
    }
    return settings, report


def evaluate_gates(scores: Scores, settings: dict) -> dict:
    """Run the app's gating on ``scores``. Works for labelled and non-driver sets."""
    cfg = GateConfig.from_dict(settings)
    reasons, accepted_correct, accepted = {}, 0, 0
    for i in range(len(scores)):
        d = decide(scores.probs[i], float(scores.dist[i]), cfg)
        if d.accepted:
            accepted += 1
            if scores.labels is not None and d.best == int(scores.labels[i]):
                accepted_correct += 1
        else:
            reasons[d.reason] = reasons.get(d.reason, 0) + 1
    n = len(scores)
    out = {"n": n, "accepted": accepted, "acceptance_rate": accepted / n if n else 0.0, "rejected_by": reasons}
    if scores.labels is not None:
        out["accepted_accuracy"] = accepted_correct / accepted if accepted else None
        out["wrong_accepted_rate"] = (accepted - accepted_correct) / n if n else 0.0
    return out
