import numpy as np

from wearable_anomaly.drift import drift_report, ks_stat, make_reference, psi


def test_same_distribution_has_low_psi():
    rng = np.random.default_rng(0)
    ref = make_reference({"x": rng.normal(60, 5, 5000)})
    assert psi(ref["x"], rng.normal(60, 5, 2000)) < 0.05
    assert ks_stat(ref["x"], rng.normal(60, 5, 2000)) < 0.05


def test_shift_is_flagged():
    rng = np.random.default_rng(1)
    ref = make_reference({"x": rng.normal(60, 5, 5000), "y": rng.normal(0, 1, 5000)})
    rep = drift_report(ref, {"x": rng.normal(66, 5, 1000), "y": rng.normal(0, 1, 1000)})
    assert rep["features"]["x"]["status"] == "alert"
    assert rep["features"]["y"]["status"] == "ok"
    assert rep["status"] == "alert"


def test_small_samples_are_not_judged():
    rng = np.random.default_rng(2)
    ref = make_reference({"x": rng.normal(0, 1, 1000)})
    rep = drift_report(ref, {"x": rng.normal(5, 1, 10)})
    assert rep["features"]["x"]["status"] == "not_enough_data" and rep["status"] == "ok"
