"""The refactored gating must behave exactly like the original inline logic in app.py."""
import json
from pathlib import Path

import numpy as np

from gating import GateConfig, decide

SETTINGS = json.loads((Path(__file__).resolve().parents[1] / "models/rejection_thresholds.json").read_text())


def original_logic(probs, nearest_distance, s):
    """Verbatim port of the pre-refactor app.py decision flow (commit 0b8c8ef)."""
    CONF, MARGIN = s["confidence_threshold"], s["margin_threshold"]
    EMB = s.get("embedding_distance_threshold", 1.0)
    RATIO = s.get("phone_group_ratio", 1.5)
    CLASS = {int(k): float(v) for k, v in s["class_confidence_thresholds"].items()}
    OVERRIDE = s.get("safe_passenger_override_threshold", 0.30)
    MAXOTHER = s.get("safe_passenger_max_other_action", 0.20)
    order = np.argsort(probs)
    best = int(order[-1]); confidence = float(probs[best]); margin = confidence - float(probs[order[-2]])
    phone_evidence = float(probs[2] + probs[4])
    strongest_non_phone = float(np.max(np.delete(probs, [2, 4])))
    if phone_evidence >= RATIO * strongest_non_phone:
        best = 2 if probs[2] >= probs[4] else 4
        confidence = float(probs[best]); margin = confidence - strongest_non_phone
    recovery = (best == 9 and confidence < CLASS.get(9, 0.0) and float(probs[0]) >= OVERRIDE
                and float(np.max(probs[1:9])) < MAXOTHER)
    if recovery:
        best = 0; confidence = float(probs[0])
        margin = confidence - float(np.max(np.delete(probs, [0, 9])))
    if nearest_distance > EMB:
        return ("not_driver", best)
    if confidence < CONF or margin < MARGIN:
        return ("unclear", best)
    if f"c{best}" in s.get("disabled_classes", []):
        return ("disabled_class", best)
    if not recovery and confidence < CLASS.get(best, 0.0):
        return ("class_uncertain", best)
    return (None, best)


def test_matches_original_on_random_inputs():
    rng = np.random.default_rng(0)
    cfg = GateConfig.from_dict(SETTINGS)
    seen = set()
    for i in range(6000):
        alpha = rng.choice([0.05, 0.2, 0.6, 1.5])
        probs = rng.dirichlet(np.full(10, alpha)).astype(np.float32)
        if i % 3 == 0:  # make the special-case branches reachable
            probs[[2, 4]] += rng.uniform(0, 0.6); probs /= probs.sum()
        if i % 5 == 0:
            probs[0] += rng.uniform(0.2, 0.5); probs[9] += rng.uniform(0.1, 0.4); probs /= probs.sum()
        dist = float(rng.uniform(0, 0.5))
        want = original_logic(probs, dist, SETTINGS)
        got = decide(probs, dist, cfg)
        assert (got.reason, got.best) == want, (probs, dist)
        seen.add(want[0])
    assert {None, "unclear", "class_uncertain", "not_driver"} <= seen


def test_new_bundle_disables_legacy_heuristics():
    cfg = GateConfig.from_dict({"legacy_heuristics": False, "class_confidence_thresholds": {"9": 0.9}})
    assert cfg.phone_group_ratio is None and cfg.safe_passenger_override_threshold is None
    probs = np.array([0.35, 0, 0.0, 0, 0.0, 0, 0, 0, 0, 0.65])
    d = decide(probs, 0.0, cfg)
    assert d.best == 9 and not d.accepted and d.reason == "class_uncertain"  # no safe-driving rescue
