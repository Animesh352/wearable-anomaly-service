"""Participant-level evaluation of nightly alerts.

A COVID-19 positive person counts as detected when an alert episode starts
between 14 days before and 7 days after their event date (symptom onset, or
the test date when no onset was reported). This is the window Mishra et al.
(2020) used on the earlier phase of the same study. An episode that started
before the window and runs into it does not count.

False alerts are measured on everyone without a COVID-19 label, as alert
episodes per 30 monitored nights. These people were not all tested, so some
of their alerts may be real illness. The rate is an upper bound on the false
alert rate, not a clean specificity.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .detectors import alert_episodes

WINDOW_BEFORE = 14
WINDOW_AFTER = 7
MIN_WINDOW_NIGHTS = 3


@dataclass
class PersonResult:
    participant: str
    positive: bool
    nights: int
    episodes: int
    eligible: bool = True
    detected: bool = False
    lead_days: float = float("nan")  # event date minus first episode start in window


def evaluate_person(scored: pd.DataFrame, column: str, threshold: float,
                    event_date: pd.Timestamp | None) -> PersonResult:
    s = scored[column].dropna()
    alerts = s.index[s.to_numpy() >= threshold]
    starts = alert_episodes(pd.DatetimeIndex(alerts))
    pid = str(scored.attrs.get("participant", ""))
    if event_date is None:
        return PersonResult(pid, False, len(s), len(starts))
    lo = event_date - pd.Timedelta(days=WINDOW_BEFORE)
    hi = event_date + pd.Timedelta(days=WINDOW_AFTER)
    in_window = s[(s.index >= lo) & (s.index <= hi)]
    eligible = len(in_window) >= MIN_WINDOW_NIGHTS
    hits = [t for t in starts if lo <= t <= hi]
    lead = float((event_date - hits[0]).days) if hits else float("nan")
    return PersonResult(pid, True, len(s), len(starts), eligible, bool(hits), lead)


def summarize(results: list[PersonResult]) -> dict:
    pos = [r for r in results if r.positive and r.eligible]
    neg = [r for r in results if not r.positive]
    nights = sum(r.nights for r in neg)
    eps = sum(r.episodes for r in neg)
    leads = [r.lead_days for r in pos if r.detected]
    return {
        "positives_eligible": len(pos),
        "positives_detected": sum(r.detected for r in pos),
        "sensitivity": float(np.mean([r.detected for r in pos])) if pos else float("nan"),
        "negatives": len(neg),
        "negative_nights": nights,
        "false_alerts_per_30_nights": 30.0 * eps / nights if nights else float("nan"),
        "median_lead_days": float(np.median(leads)) if leads else float("nan"),
    }


def bootstrap_ci(results: list[PersonResult], n_boot: int = 1000, seed: int = 0) -> dict:
    """Percentile intervals, resampling positives and negatives separately."""
    rng = np.random.default_rng(seed)
    pos = np.array([r.detected for r in results if r.positive and r.eligible], dtype=float)
    neg_n = np.array([r.nights for r in results if not r.positive], dtype=float)
    neg_e = np.array([r.episodes for r in results if not r.positive], dtype=float)
    sens, far = [], []
    for _ in range(n_boot):
        if len(pos):
            sens.append(pos[rng.integers(0, len(pos), len(pos))].mean())
        if len(neg_n):
            idx = rng.integers(0, len(neg_n), len(neg_n))
            far.append(30.0 * neg_e[idx].sum() / max(neg_n[idx].sum(), 1.0))

    def q(a):
        return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))] if a else [None, None]

    return {"sensitivity_ci": q(sens), "false_alerts_ci": q(far)}


def chance_hit_rate(scored: pd.DataFrame, column: str, threshold: float, event_date: pd.Timestamp,
                    exclusion_days: int = 30) -> float:
    """How often the same alerts would "detect" a made-up event date.

    Moves the event date to every other day in the person's record that is at
    least ``exclusion_days`` from the real one, and returns the share of those
    fake dates that count as detected. A person who alerts often gets a high
    value here, which is the hit rate their alerts would earn by luck alone.
    """
    s = scored[column].dropna()
    if s.empty:
        return float("nan")
    hits = []
    for d in pd.date_range(s.index.min() + pd.Timedelta(days=WINDOW_BEFORE),
                           s.index.max() - pd.Timedelta(days=WINDOW_AFTER)):
        if abs((d - event_date).days) < exclusion_days:
            continue
        r = evaluate_person(scored, column, threshold, d)
        if r.eligible:
            hits.append(r.detected)
    return float(np.mean(hits)) if hits else float("nan")


def episode_counts(dates: np.ndarray, scores: np.ndarray, thresholds: np.ndarray,
                   max_gap_days: int = 2) -> np.ndarray:
    """Alert episodes at every threshold at once (same rule as detectors.alert_episodes)."""
    if len(scores) == 0:
        return np.zeros(len(thresholds), dtype=int)
    days = dates.astype("datetime64[D]").astype(np.int64).astype(float)
    alert = scores[:, None] >= thresholds[None, :]
    marked = np.where(alert, days[:, None], -1e9)
    prev = np.maximum.accumulate(marked, axis=0)
    prev = np.vstack([np.full((1, len(thresholds)), -1e9), prev[:-1]])
    starts = alert & ((days[:, None] - prev) > max_gap_days)
    return starts.sum(axis=0)


def poisson_binomial_tail(probs: np.ndarray, observed: int) -> float:
    """P(X >= observed) when X is a sum of independent Bernoulli(p_i)."""
    dist = np.zeros(len(probs) + 1)
    dist[0] = 1.0
    for p in probs:
        dist[1:] = dist[1:] * (1 - p) + dist[:-1] * p
        dist[0] *= 1 - p
    return float(dist[observed:].sum())
