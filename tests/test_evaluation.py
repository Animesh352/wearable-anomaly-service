import numpy as np
import pandas as pd

from wearable_anomaly.evaluation import PersonResult, bootstrap_ci, chance_hit_rate, evaluate_person, summarize


def _scored(values, start="2024-01-01"):
    idx = pd.date_range(start, periods=len(values), freq="D")
    return pd.DataFrame({"s": values}, index=idx)


def test_episode_inside_window_counts_with_lead_time():
    vals = np.zeros(40)
    vals[25:27] = 5  # alert on Jan 26, event on Jan 30
    r = evaluate_person(_scored(vals), "s", 3.0, pd.Timestamp("2024-01-30"))
    assert r.detected and r.lead_days == 4 and r.episodes == 1


def test_episode_that_started_before_window_does_not_count():
    vals = np.zeros(40)
    vals[0:30] = 5  # one long episode starting Jan 1
    r = evaluate_person(_scored(vals), "s", 3.0, pd.Timestamp("2024-01-30"))
    assert not r.detected


def test_too_little_data_in_window_is_not_eligible():
    r = evaluate_person(_scored(np.zeros(10)), "s", 3.0, pd.Timestamp("2024-03-01"))
    assert not r.eligible


def test_false_alert_rate_is_per_30_nights():
    res = [PersonResult("a", False, 60, 2), PersonResult("b", False, 30, 1),
           PersonResult("c", True, 50, 1, True, True, 2.0), PersonResult("d", True, 50, 0, True, False)]
    s = summarize(res)
    assert s["false_alerts_per_30_nights"] == 30 * 3 / 90
    assert s["sensitivity"] == 0.5
    ci = bootstrap_ci(res, n_boot=200)
    assert 0 <= ci["sensitivity_ci"][0] <= 0.5 <= ci["sensitivity_ci"][1] <= 1


def test_chance_rate_reflects_how_often_someone_alerts():
    quiet = np.zeros(200)
    quiet[100:103] = 5
    noisy = np.zeros(200)
    noisy[::10] = 5
    event = pd.Timestamp("2024-01-01") + pd.Timedelta(days=103)
    assert chance_hit_rate(_scored(quiet), "s", 3.0, event) == 0.0
    assert chance_hit_rate(_scored(noisy), "s", 3.0, event) > 0.9


def test_episode_counts_matches_alert_episodes():
    import numpy as np
    import pandas as pd

    from wearable_anomaly.detectors import alert_episodes
    from wearable_anomaly.evaluation import episode_counts

    rng = np.random.default_rng(1)
    dates = pd.date_range("2025-01-01", periods=120).to_numpy()
    keep = rng.random(120) > 0.2
    dates, scores = dates[keep], rng.normal(0, 3, keep.sum())
    thresholds = np.array([-1.0, 0.0, 2.0, 4.0, 6.0])
    got = episode_counts(dates, scores, thresholds)
    want = [len(alert_episodes(pd.DatetimeIndex(dates[scores >= t]))) for t in thresholds]
    assert list(got) == want


def test_poisson_binomial_tail():
    import numpy as np

    from wearable_anomaly.evaluation import poisson_binomial_tail

    assert poisson_binomial_tail(np.array([0.5, 0.5]), 0) == 1.0
    assert abs(poisson_binomial_tail(np.array([0.5, 0.5]), 2) - 0.25) < 1e-12
    assert abs(poisson_binomial_tail(np.array([0.2, 0.5, 0.9]), 3) - 0.09) < 1e-12
