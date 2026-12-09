"""Turn raw heart rate and step samples into one row of features per day.

The same function is used to build the offline dataset and inside the API,
so the model sees features computed the same way in both places.

A minute counts as "resting" when it has a heart rate reading and no steps
were recorded in that minute or the 11 minutes before it. This follows the
resting heart rate definition used by Mishra et al. (2020) on the same cohort.
The night belongs to the date it ends on: the night of 2024-03-05 is
00:00 to 06:59 on 2024-03-05.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

REST_WINDOW_MIN = 12
NIGHT_START_HOUR = 0
NIGHT_END_HOUR = 7  # exclusive

FEATURE_COLUMNS = [
    "night_rhr",
    "night_hr_p10",
    "night_hr_std",
    "night_rest_minutes",
    "day_rhr",
    "steps_total",
    "hr_minutes",
    "median_sample_gap_s",
]


def _clean(df: pd.DataFrame, value: str) -> pd.DataFrame:
    """Parse timestamps and values, dropping rows that do not parse."""
    if df.empty:
        return pd.DataFrame({"timestamp": pd.Series(dtype="datetime64[ns]"), value: pd.Series(dtype=float)})
    out = pd.DataFrame({
        "timestamp": pd.to_datetime(df["timestamp"], errors="coerce", format="ISO8601"),
        value: pd.to_numeric(df[value], errors="coerce"),
    })
    return out.dropna()


def _per_minute_hr(hr: pd.DataFrame) -> pd.Series:
    ts = pd.to_datetime(hr["timestamp"])
    s = pd.Series(hr["heartrate"].to_numpy(dtype=float), index=ts)
    s = s[(s >= 30) & (s <= 220)]  # drop physiologically implausible readings
    return s.groupby(s.index.floor("min")).median()


def _per_minute_steps(steps: pd.DataFrame) -> pd.Series:
    if steps.empty:
        return pd.Series(dtype=float)
    ts = pd.to_datetime(steps["timestamp"])
    s = pd.Series(steps["steps"].to_numpy(dtype=float), index=ts)
    s = s[s >= 0]
    return s.groupby(s.index.floor("min")).sum()


def daily_features(hr: pd.DataFrame, steps: pd.DataFrame) -> pd.DataFrame:
    """Compute daily features.

    hr: columns ``timestamp`` and ``heartrate`` (any sampling rate).
    steps: columns ``timestamp`` and ``steps`` (counts, any interval; minutes
    with no row are treated as zero steps).

    Returns a frame indexed by date (``datetime64[ns]``, normalized to
    midnight) with the columns in ``FEATURE_COLUMNS``.
    """
    hr = _clean(hr, "heartrate")
    steps = _clean(steps, "steps")
    if hr.empty:
        return pd.DataFrame(columns=FEATURE_COLUMNS, index=pd.DatetimeIndex([], name="date"))

    hr_ts = pd.to_datetime(hr["timestamp"]).sort_values()
    gaps = hr_ts.diff().dt.total_seconds()
    gap_by_day = gaps.groupby(hr_ts.dt.normalize().to_numpy()).median()

    hr_min = _per_minute_hr(hr)
    if hr_min.empty:
        return pd.DataFrame(columns=FEATURE_COLUMNS, index=pd.DatetimeIndex([], name="date"))
    st_min = _per_minute_steps(steps)

    start = hr_min.index.min().normalize() - pd.Timedelta(minutes=REST_WINDOW_MIN)
    end = hr_min.index.max()
    grid = pd.date_range(start, end, freq="min")
    st_grid = st_min.reindex(grid, fill_value=0.0)
    recent_steps = st_grid.rolling(REST_WINDOW_MIN, min_periods=1).sum()
    resting = recent_steps.reindex(hr_min.index).fillna(0.0) == 0

    frame = pd.DataFrame({"hr": hr_min, "rest": resting})
    frame["date"] = frame.index.normalize()
    hours = frame.index.hour
    frame["night"] = (hours >= NIGHT_START_HOUR) & (hours < NIGHT_END_HOUR)

    rest = frame[frame["rest"]]
    night = rest[rest["night"]]

    out = pd.DataFrame(index=pd.DatetimeIndex(sorted(frame["date"].unique()), name="date"))
    g_night = night.groupby("date")["hr"]
    out["night_rhr"] = g_night.median()
    out["night_hr_p10"] = g_night.quantile(0.10)
    out["night_hr_std"] = g_night.std()
    out["night_rest_minutes"] = g_night.size()
    out["day_rhr"] = rest.groupby("date")["hr"].median()
    steps_daily = st_min.groupby(st_min.index.normalize()).sum() if not st_min.empty else pd.Series(dtype=float)
    out["steps_total"] = steps_daily.reindex(out.index).fillna(0.0)
    out["hr_minutes"] = frame.groupby("date").size()
    out["median_sample_gap_s"] = gap_by_day.reindex(out.index)
    out["night_rest_minutes"] = out["night_rest_minutes"].fillna(0).astype(int)
    out["hr_minutes"] = out["hr_minutes"].fillna(0).astype(int)
    return out[FEATURE_COLUMNS].astype(float).replace([np.inf, -np.inf], np.nan)
