import numpy as np
import pandas as pd

from wearable_anomaly.detectors import SCORES, DetectorConfig, alert_episodes, score_history


def test_no_score_until_baseline_has_enough_nights(days):
    scored = score_history(days(40))
    assert not scored["baseline_ready"].iloc[:10].any()
    assert scored["baseline_ready"].iloc[10:].all()


def test_scores_do_not_change_when_later_nights_arrive(days):
    full = days(60, bumps={50: 12, 51: 12})
    early = score_history(full.iloc[:45])
    late = score_history(full)
    cols = [*SCORES[:-1], *[f"s_{s}" for s in SCORES[:-1]]]  # iforest is empty without a model
    pd.testing.assert_frame_equal(early[cols], late.loc[early.index, cols])


def test_resting_hr_jump_raises_every_score(days):
    scored = score_history(days(60, bumps={55: 10, 56: 10}))
    quiet, bump = scored.iloc[20:50], scored.loc[pd.Timestamp("2024-02-26")]
    for name in ["rule_delta", "rhr_z", "cusum", "multi_z"]:
        assert bump[f"s_{name}"] > quiet[f"s_{name}"].max(), name


def test_short_nights_are_skipped(days):
    d = days(40)
    d.iloc[30, d.columns.get_loc("night_rest_minutes")] = 5
    scored = score_history(d, DetectorConfig(min_night_minutes=20))
    assert d.index[30] not in scored.index


def test_smoothing_needs_a_recent_previous_night(days):
    d = days(40).drop(pd.date_range("2024-01-31", "2024-02-04"))
    scored = score_history(d)
    first_after_gap = scored.loc[pd.Timestamp("2024-02-05")]
    assert np.isnan(first_after_gap["s_rhr_z"])
    assert not np.isnan(first_after_gap["rhr_z"])


def test_alert_episodes_merge_close_nights():
    dates = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-04", "2024-01-10"])
    assert alert_episodes(dates) == [pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-10")]
