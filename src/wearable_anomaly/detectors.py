"""Nightly anomaly scores for one person's history of daily features.

Every score on a given night uses only that night and the nights before it,
so the same code runs offline over a whole history and online in the API.

Scores:
    rule_delta  night resting HR minus the median of all earlier valid nights,
                in bpm. This is a simplified version of the overnight rule in
                Alavi et al. (2022), kept as a published-method baseline.
    rhr_z       robust z-score of night resting HR against the last 28 days.
    cusum       one-sided CUSUM of rhr_z (Mishra et al., 2020, used a CUSUM
                on resting HR residuals for their online detector).
    multi_z     mean of four robust z-scores: night resting HR, night 10th
                percentile HR, all-day resting HR, and negated daily steps.
    iforest     isolation forest on the five robust z-scores, trained on
                nights from people without a COVID-19 label. Higher means
                more unusual. Only filled when a fitted model is passed in.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

Z_FEATURES = {
    # feature: (sign, floor on the scale in feature units)
    "night_rhr": (1.0, 1.0),
    "night_hr_p10": (1.0, 1.0),
    "day_rhr": (1.0, 1.0),
    "steps_total": (-1.0, 500.0),
    "night_hr_std": (1.0, 0.5),
}
MULTI_Z = ["night_rhr", "night_hr_p10", "day_rhr", "steps_total"]
IFOREST_INPUTS = [f"z_{f}" for f in Z_FEATURES]
SCORES = ["rule_delta", "rhr_z", "cusum", "multi_z", "iforest"]


@dataclass(frozen=True)
class DetectorConfig:
    min_night_minutes: int = 20
    baseline_days: int = 28
    min_baseline_nights: int = 10
    z_clip: float = 8.0
    cusum_k: float = 0.5
    smooth_nights: int = 3  # nights averaged before thresholding (chosen on dev, see results/ablation_dev.csv)
    smooth_max_gap_days: int = 3


def _robust_z(values: np.ndarray, history: np.ndarray, floor: float) -> float:
    med = np.median(history)
    mad = 1.4826 * np.median(np.abs(history - med))
    return (values - med) / max(mad, floor)


def score_history(
    days: pd.DataFrame,
    cfg: DetectorConfig | None = None,
    iforest=None,
) -> pd.DataFrame:
    """Score every valid night in one person's daily feature table.

    ``days`` is indexed by date (one row per day, any order) and has the
    columns from ``features.FEATURE_COLUMNS``. Returns a frame with one row per
    valid night, the z-scores, the raw scores in ``SCORES``, their
    smoothed versions (``s_<score>``) and ``baseline_ready``.
    """
    cfg = cfg or DetectorConfig()
    d = days.sort_index()
    d = d[d["night_rest_minutes"] >= cfg.min_night_minutes].dropna(subset=["night_rhr"])
    if d.empty:
        return pd.DataFrame(columns=["baseline_ready", *SCORES])

    dates = d.index.to_numpy()
    out = pd.DataFrame(index=d.index)
    zcols = {f: np.full(len(d), np.nan) for f in Z_FEATURES}
    ready = np.zeros(len(d), dtype=bool)
    rule = np.full(len(d), np.nan)
    rhr = d["night_rhr"].to_numpy()

    window = np.timedelta64(cfg.baseline_days, "D")
    for i in range(len(d)):
        if i > 0:
            rule[i] = rhr[i] - np.median(rhr[:i])
        lo = np.searchsorted(dates, dates[i] - window, side="left")
        if i - lo < cfg.min_baseline_nights:
            continue
        ready[i] = True
        for f, (sign, floor) in Z_FEATURES.items():
            hist = d[f].to_numpy()[lo:i]
            hist = hist[~np.isnan(hist)]
            v = d[f].iat[i]
            if len(hist) < cfg.min_baseline_nights or np.isnan(v):
                continue
            zcols[f][i] = np.clip(sign * _robust_z(v, hist, floor), -cfg.z_clip, cfg.z_clip)

    out["baseline_ready"] = ready
    for f, z in zcols.items():
        out[f"z_{f}"] = z
    out["rule_delta"] = np.where(ready, rule, np.nan)
    out["rhr_z"] = out["z_night_rhr"]

    cus = np.full(len(d), np.nan)
    s = 0.0
    for i, z in enumerate(out["rhr_z"].to_numpy()):
        if np.isnan(z):
            continue
        s = max(0.0, s + z - cfg.cusum_k)
        cus[i] = s
    out["cusum"] = cus

    out["multi_z"] = out[[f"z_{f}" for f in MULTI_Z]].mean(axis=1, skipna=False)
    if iforest is not None:
        x = out[IFOREST_INPUTS]
        ok = x.notna().all(axis=1).to_numpy()
        vals = np.full(len(d), np.nan)
        if ok.any():
            vals[ok] = -iforest.score_samples(x.to_numpy()[ok])
        out["iforest"] = vals
    else:
        out["iforest"] = np.nan

    for name in SCORES:
        out[f"s_{name}"] = _smooth(out[name], cfg)
    return out


def _smooth(score: pd.Series, cfg: DetectorConfig) -> pd.Series:
    """Mean of this night and the previous valid night(s) within a short gap."""
    if cfg.smooth_nights <= 1:
        return score
    vals = score.to_numpy(dtype=float)
    dates = score.index.to_numpy()
    out = np.full(len(vals), np.nan)
    gap = np.timedelta64(cfg.smooth_max_gap_days, "D")
    for i in range(len(vals)):
        if np.isnan(vals[i]):
            continue
        take = [vals[i]]
        j = i - 1
        while j >= 0 and len(take) < cfg.smooth_nights and dates[i] - dates[j] <= gap:
            if not np.isnan(vals[j]):
                take.append(vals[j])
            j -= 1
        if len(take) == cfg.smooth_nights:
            out[i] = float(np.mean(take))
    return pd.Series(out, index=score.index)


def alert_episodes(alert_dates: pd.DatetimeIndex, max_gap_days: int = 2) -> list[pd.Timestamp]:
    """Merge alert nights that are close together and return each episode's first night."""
    starts: list[pd.Timestamp] = []
    prev = None
    for t in sorted(alert_dates):
        if prev is None or (t - prev).days > max_gap_days:
            starts.append(t)
        prev = t
    return starts
