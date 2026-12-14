"""Accept/reject logic for DriverState, shared by the Flask app and calibration.

The calibration script evaluates thresholds with exactly this function, so the
numbers it reports are what the deployed app will do.

Legacy bundles (the MobileNetV2 ensemble in models/) keep two hand-written
heuristics, the phone-group vote and the safe-driving recovery. New bundles
write ``"legacy_heuristics": false`` and run on calibrated thresholds only.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

MESSAGES = {
    "not_driver": "Can't proceed: this doesn't look like a driver-in-vehicle image. Upload a clear driver photo.",
    "unclear": "Unclear image: I can't identify the driver activity confidently. Try a clearer photo.",
    "class_uncertain": "Unclear image: the driving activity is too uncertain to label. Try a clearer photo.",
}


@dataclass
class GateConfig:
    confidence_threshold: float = 0.45
    margin_threshold: float = 0.08
    embedding_distance_threshold: float = 1.0
    class_confidence_thresholds: dict = field(default_factory=dict)
    disabled_classes: tuple = ()
    disabled_class_message: str = "The activity is not reliable enough to classify."
    phone_group_ratio: Optional[float] = 1.5
    safe_passenger_override_threshold: Optional[float] = 0.30
    safe_passenger_max_other_action: float = 0.20

    @classmethod
    def from_dict(cls, d: dict) -> "GateConfig":
        legacy = d.get("legacy_heuristics", True)
        return cls(
            confidence_threshold=float(d.get("confidence_threshold", 0.45)),
            margin_threshold=float(d.get("margin_threshold", 0.08)),
            embedding_distance_threshold=float(d.get("embedding_distance_threshold", 1.0)),
            class_confidence_thresholds={int(k): float(v) for k, v in d.get("class_confidence_thresholds", {}).items()},
            disabled_classes=tuple(d.get("disabled_classes", [])),
            disabled_class_message=d.get("disabled_class_message", "The activity is not reliable enough to classify."),
            phone_group_ratio=float(d.get("phone_group_ratio", 1.5)) if legacy else None,
            safe_passenger_override_threshold=float(d.get("safe_passenger_override_threshold", 0.30)) if legacy else None,
            safe_passenger_max_other_action=float(d.get("safe_passenger_max_other_action", 0.20)),
        )


@dataclass
class Decision:
    accepted: bool
    reason: Optional[str]  # not_driver | unclear | disabled_class | class_uncertain
    best: int
    confidence: float
    margin: float
    safe_recovery: bool = False


def nearest_distance(bank: np.ndarray, embedding: np.ndarray, chunk: int = 2048) -> float:
    """Cosine distance to the closest reference embedding (bank rows are L2-normalised)."""
    embedding = embedding.astype(np.float32)
    embedding = embedding / max(float(np.linalg.norm(embedding)), 1e-12)
    nearest = 1.0
    for start in range(0, len(bank), chunk):
        similarities = bank[start:start + chunk] @ embedding
        nearest = min(nearest, float(1.0 - np.max(similarities)))
    return nearest


def decide(probs, distance: float, cfg: GateConfig) -> Decision:
    probs = np.asarray(probs)
    order = np.argsort(probs)
    best = int(order[-1])
    confidence = float(probs[best])
    margin = confidence - float(probs[order[-2]])

    # Legacy: if combined phone evidence clearly beats every non-phone class,
    # pick the stronger hand and measure the margin against non-phone classes.
    if cfg.phone_group_ratio is not None:
        phone_evidence = float(probs[2] + probs[4])
        strongest_non_phone = float(np.max(np.delete(probs, [2, 4])))
        if phone_evidence >= cfg.phone_group_ratio * strongest_non_phone:
            best = 2 if probs[2] >= probs[4] else 4
            confidence = float(probs[best])
            margin = confidence - strongest_non_phone

    # Legacy: recover "safe driving" from a weak "talking to passenger" call.
    recovery = False
    if cfg.safe_passenger_override_threshold is not None:
        recovery = (
            best == 9
            and confidence < cfg.class_confidence_thresholds.get(9, 0.0)
            and float(probs[0]) >= cfg.safe_passenger_override_threshold
            and float(np.max(probs[1:9])) < cfg.safe_passenger_max_other_action
        )
        if recovery:
            best = 0
            confidence = float(probs[0])
            margin = confidence - float(np.max(np.delete(probs, [0, 9])))

    if distance > cfg.embedding_distance_threshold:
        return Decision(False, "not_driver", best, confidence, margin, recovery)
    if confidence < cfg.confidence_threshold or margin < cfg.margin_threshold:
        return Decision(False, "unclear", best, confidence, margin, recovery)
    if f"c{best}" in cfg.disabled_classes:
        return Decision(False, "disabled_class", best, confidence, margin, recovery)
    if not recovery and confidence < cfg.class_confidence_thresholds.get(best, 0.0):
        return Decision(False, "class_uncertain", best, confidence, margin, recovery)
    return Decision(True, None, best, confidence, margin, recovery)


def message_for(decision: Decision, cfg: GateConfig) -> str:
    if decision.reason == "disabled_class":
        return f"Can't proceed with this image. {cfg.disabled_class_message}"
    return MESSAGES[decision.reason]
