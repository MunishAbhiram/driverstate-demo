import numpy as np
import pytest

import calibration as cal


def test_driver_split_is_disjoint_and_balanced():
    counts = {f"p{i:03d}": 700 + 13 * i for i in range(26)}
    a = cal.driver_split(counts, seed=1)
    assert set(a) == set(counts) and set(a.values()) == {"train", "val", "test"}
    total = sum(counts.values())
    for name, want in zip(("train", "val", "test"), (0.6, 0.2, 0.2)):
        share = sum(counts[s] for s, v in a.items() if v == name) / total
        assert abs(share - want) < 0.08
    assert cal.driver_split(counts, seed=1) == a  # deterministic
    assert cal.driver_split(counts, seed=2) != a  # but seed-dependent


def test_driver_split_needs_three_drivers():
    with pytest.raises(ValueError):
        cal.driver_split({"a": 10, "b": 10})


def _synthetic(n, rng, acc=0.85, dist_mu=0.05):
    labels = rng.integers(0, 10, n)
    probs = rng.dirichlet(np.full(10, 0.3), n)
    right = rng.random(n) < acc
    for i in np.where(right)[0]:  # push mass to the true class on correct samples
        probs[i] = 0.2 * probs[i]; probs[i, labels[i]] += 0.8
    return cal.Scores(probs, np.abs(rng.normal(dist_mu, 0.02, n)), labels)


def test_calibration_hits_target_precision_and_runs_through_app_gates():
    rng = np.random.default_rng(0)
    val, test = _synthetic(4000, rng), _synthetic(4000, rng)
    settings, report = cal.calibrate_thresholds(val, target_precision=0.9, min_support=25)
    assert settings["legacy_heuristics"] is False
    val_eval = cal.evaluate_gates(val, settings)
    assert val_eval["accepted_accuracy"] >= 0.9 - 0.02
    test_eval = cal.evaluate_gates(test, settings)
    assert test_eval["accepted_accuracy"] >= 0.88 and test_eval["acceptance_rate"] > 0.3
    assert report["calibration_source"] == "statefarm_val_only"


def test_negatives_cap_false_acceptance():
    rng = np.random.default_rng(1)
    val = _synthetic(3000, rng, dist_mu=0.10)
    neg = cal.Scores(rng.dirichlet(np.full(10, 0.3), 600), np.abs(rng.normal(0.08, 0.03, 600)))  # overlaps valid photos
    settings, report = cal.calibrate_thresholds(val, neg_cal=neg, max_far=0.05)
    assert report["ood"]["chosen"] == "negatives_far_limit"
    far = cal.evaluate_gates(neg, settings)["acceptance_rate"]
    assert far <= 0.05 + 1e-9
    assert "negatives" in report["calibration_source"]


def test_unreachable_class_is_flagged_and_gated_hard():
    rng = np.random.default_rng(2)
    s = _synthetic(3000, rng, acc=0.9)
    mask = s.probs.argmax(1) == 3  # make class 3 predictions useless
    s.labels[mask] = (s.labels[mask] + 1) % 10
    settings, report = cal.calibrate_thresholds(s, min_support=25)
    assert "c3" in report["low_reliability_classes"]
    assert settings["class_confidence_thresholds"]["3"] == 0.99


def test_metrics_basic():
    m = cal.classification_metrics([0, 0, 1, 1], [0, 1, 1, 1], k=2)
    assert m["accuracy"] == 0.75
    assert m["per_class"]["c1"]["recall"] == 1.0
