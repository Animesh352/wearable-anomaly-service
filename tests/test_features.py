import pandas as pd

from wearable_anomaly.features import FEATURE_COLUMNS, daily_features


def _minutes(start, end, freq="1min"):
    return pd.date_range(start, end, freq=freq, inclusive="left")


def test_night_resting_hr_is_median_of_quiet_night_minutes():
    ts = _minutes("2024-03-05 00:00", "2024-03-05 07:00")
    hr = pd.DataFrame({"timestamp": ts, "heartrate": 58.0})
    steps = pd.DataFrame({"timestamp": [], "steps": []})
    out = daily_features(hr, steps)
    row = out.loc[pd.Timestamp("2024-03-05")]
    assert list(out.columns) == FEATURE_COLUMNS
    assert row["night_rhr"] == 58.0
    assert row["night_rest_minutes"] == 420


def test_minutes_after_steps_are_not_resting():
    ts = _minutes("2024-03-05 00:00", "2024-03-05 01:00")
    hr = pd.DataFrame({"timestamp": ts, "heartrate": [60.0] * 30 + [90.0] * 30})
    # a single step at 00:30 makes 00:30 to 00:41 non-resting
    steps = pd.DataFrame({"timestamp": [pd.Timestamp("2024-03-05 00:30")], "steps": [12]})
    row = daily_features(hr, steps).loc[pd.Timestamp("2024-03-05")]
    assert row["night_rest_minutes"] == 60 - 12
    assert row["steps_total"] == 12


def test_bad_rows_are_dropped():
    hr = pd.DataFrame({
        "timestamp": ["2024-03-05 01:00:00", "2024-03-05 0-1:59:59", "2024-03-05 02:00:00", "2024-03-05 03:00:00"],
        "heartrate": [60, 61, 400, "x"],
    })
    out = daily_features(hr, pd.DataFrame({"timestamp": [], "steps": []}))
    assert out.loc[pd.Timestamp("2024-03-05"), "night_rest_minutes"] == 1


def test_evening_minutes_count_for_day_but_not_night():
    ts = _minutes("2024-03-05 20:00", "2024-03-05 22:00")
    hr = pd.DataFrame({"timestamp": ts, "heartrate": 70.0})
    row = daily_features(hr, pd.DataFrame({"timestamp": [], "steps": []})).loc[pd.Timestamp("2024-03-05")]
    assert row["night_rest_minutes"] == 0
    assert pd.isna(row["night_rhr"])
    assert row["day_rhr"] == 70.0


def test_empty_input_returns_empty_frame():
    out = daily_features(pd.DataFrame({"timestamp": [], "heartrate": []}),
                         pd.DataFrame({"timestamp": [], "steps": []}))
    assert out.empty and list(out.columns) == FEATURE_COLUMNS
