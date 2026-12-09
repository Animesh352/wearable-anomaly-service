"""Input drift checks against a stored reference sample.

The reference is a set of quantile bin edges and bin shares per feature,
computed from the nights the model was calibrated on. New data is scored
with the population stability index (PSI) and a two-sample
Kolmogorov-Smirnov statistic computed against the stored quantiles.

Usual reading of PSI: below 0.1 no meaningful shift, 0.1 to 0.25 moderate
shift, above 0.25 large shift.
"""

from __future__ import annotations

import numpy as np

PSI_WARN = 0.1
PSI_ALERT = 0.25
N_BINS = 10
EPS = 1e-4


def make_reference(values: dict[str, np.ndarray], n_bins: int = N_BINS) -> dict:
    ref = {}
    for name, v in values.items():
        v = np.asarray(v, dtype=float)
        v = v[~np.isnan(v)]
        qs = np.unique(np.quantile(v, np.linspace(0, 1, n_bins + 1)))
        edges = qs[1:-1]  # inner edges; outer bins are open-ended
        if len(edges) == 0:  # (nearly) constant feature: one bin for the value, one either side
            edges = np.array([qs[0], qs[-1] + 1e-9])
        counts = np.bincount(np.searchsorted(edges, v, side="right"), minlength=len(edges) + 1)
        ref[name] = {
            "edges": edges.tolist(),
            "shares": (counts / counts.sum()).tolist(),
            "quantiles": np.quantile(v, np.linspace(0, 1, 101)).tolist(),
            "n": int(len(v)),
        }
    return ref


def psi(ref_feature: dict, values: np.ndarray) -> float:
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return float("nan")
    edges = np.asarray(ref_feature["edges"])
    expected = np.asarray(ref_feature["shares"])
    counts = np.bincount(np.searchsorted(edges, v, side="right"), minlength=len(edges) + 1)
    actual = counts / counts.sum()
    e = np.clip(expected, EPS, None)
    a = np.clip(actual, EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def ks_stat(ref_feature: dict, values: np.ndarray) -> float:
    """KS distance between the new sample and the reference percentiles."""
    v = np.sort(np.asarray(values, dtype=float))
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return float("nan")
    q = np.asarray(ref_feature["quantiles"])
    grid = np.unique(np.concatenate([q, v]))
    ref_cdf = np.interp(grid, q, np.linspace(0, 1, len(q)), left=0.0, right=1.0)
    new_cdf = np.searchsorted(v, grid, side="right") / len(v)
    return float(np.max(np.abs(ref_cdf - new_cdf)))


def drift_report(reference: dict, values: dict[str, np.ndarray], min_samples: int = 50) -> dict:
    features = {}
    worst = "ok"
    for name, ref_f in reference.items():
        v = np.asarray(values.get(name, []), dtype=float)
        n = int(np.sum(~np.isnan(v))) if len(v) else 0
        if n < min_samples:
            features[name] = {"n": n, "psi": None, "ks": None, "status": "not_enough_data"}
            continue
        p = psi(ref_f, v)
        status = "alert" if p >= PSI_ALERT else "warn" if p >= PSI_WARN else "ok"
        if status == "alert" or (status == "warn" and worst == "ok"):
            worst = status
        features[name] = {"n": n, "psi": round(p, 4), "ks": round(ks_stat(ref_f, v), 4), "status": status}
    return {"status": worst, "features": features}
