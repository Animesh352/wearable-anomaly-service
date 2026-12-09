"""Score every participant, fit the isolation forest, calibrate thresholds on the
dev split and report results on the held-out test split.

Usage:
    python scripts/run_experiment.py --features data/processed/daily_features.parquet \
        --labels data/labels/covid_positives.csv --out results --model-dir models
"""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from wearable_anomaly.detectors import IFOREST_INPUTS, SCORES, DetectorConfig, _smooth, score_history
from wearable_anomaly.drift import make_reference
from wearable_anomaly.evaluation import bootstrap_ci, chance_hit_rate, evaluate_person, summarize

CFG = DetectorConfig()
PAUC_BUDGETS = np.linspace(0.1, 1.0, 19)
BUDGETS = [0.25, 0.5]  # false alert episodes per 30 nights, chosen on dev
RULE_FIXED_BPM = 4.0
DRIFT_FEATURES = ["night_rhr", "night_hr_p10", "day_rhr", "steps_total", "night_rest_minutes",
                  "median_sample_gap_s", *IFOREST_INPUTS]
NAMES = {
    "rule_delta": "Overnight rule (bpm above long-run median)",
    "rhr_z": "Resting HR z-score (28-day baseline)",
    "cusum": "CUSUM on resting HR z-score",
    "multi_z": "Mean of four z-scores (HR and steps)",
    "iforest": "Isolation forest on five z-scores",
}


def assign_split(pid: str, salt: str = "wearable-anomaly-v1") -> str:
    h = int(hashlib.sha256(f"{salt}:{pid}".encode()).hexdigest()[:8], 16)
    return "test" if h % 2 else "dev"


def _score_one(args):
    pid, frame, cfg = args
    days = frame.set_index("date")
    scored = score_history(days, cfg)
    scored["participant"] = pid
    return scored


def pick_primary_device(feats: pd.DataFrame) -> pd.DataFrame:
    valid = feats[feats["night_rest_minutes"] >= CFG.min_night_minutes]
    counts = valid.groupby(["participant", "device_group"]).size().rename("n").reset_index()
    best = counts.sort_values("n", ascending=False).drop_duplicates("participant")
    keep = feats.merge(best[["participant", "device_group"]], on=["participant", "device_group"])
    return keep


def mean_sensitivity(points: list[dict]) -> float:
    """Average best sensitivity over false alert budgets 0.1 to 1.0 per 30 nights."""
    if not points:
        return float("nan")
    fa = np.array([p["false_alerts_per_30_nights"] for p in points])
    se = np.array([p["sensitivity"] for p in points])
    vals = [se[fa <= b].max() if (fa <= b).any() else 0.0 for b in PAUC_BUDGETS]
    return float(np.mean(vals))


def results_at(scored_by_pid, column, threshold, events, pids):
    out = []
    for pid in pids:
        s = scored_by_pid[pid]
        s.attrs["participant"] = pid
        out.append(evaluate_person(s, column, threshold, events.get(pid)))
    return out


def main() -> None:
    global CFG
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--model-dir", default="models")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--smooth-nights", type=int, default=CFG.smooth_nights)
    ap.add_argument("--baseline-days", type=int, default=CFG.baseline_days)
    ap.add_argument("--dev-only", action="store_true", help="report dev results only (for ablations)")
    args = ap.parse_args()
    CFG = DetectorConfig(smooth_nights=args.smooth_nights, baseline_days=args.baseline_days)
    out_dir, model_dir = Path(args.out), Path(args.model_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    feats = pick_primary_device(pd.read_parquet(args.features))
    feats["date"] = pd.to_datetime(feats["date"])
    labels = pd.read_csv(args.labels, parse_dates=["test_date", "symptom_onset"])
    labels["event_date"] = labels["symptom_onset"].fillna(labels["test_date"])
    events = dict(zip(labels["participant"], labels["event_date"], strict=True))

    meta = feats.groupby("participant").agg(device_group=("device_group", "first"),
                                            device=("device", "first")).reset_index()
    meta["positive"] = meta["participant"].isin(events)
    meta["split"] = meta["participant"].map(assign_split)
    meta.to_csv(out_dir / "participants.csv", index=False)

    print("scoring", len(meta), "participants")
    groups = [(pid, g.drop(columns=["participant"]), CFG) for pid, g in feats.groupby("participant")]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        scored = pd.concat(list(ex.map(_score_one, groups, chunksize=8)))
    scored.index.name = "date"
    scored = scored.reset_index()

    # isolation forest: fit on dev nights from people without a COVID-19 label
    dev_neg = set(meta.loc[(meta.split == "dev") & ~meta.positive, "participant"])
    fit_rows = scored[scored.participant.isin(dev_neg)][IFOREST_INPUTS].dropna()
    fit_rows = fit_rows.sample(n=min(len(fit_rows), 200_000), random_state=0)
    iforest = IsolationForest(n_estimators=200, max_samples=256, random_state=0).fit(fit_rows.to_numpy())
    ok = scored[IFOREST_INPUTS].notna().all(axis=1)
    scored["iforest"] = np.nan
    scored.loc[ok, "iforest"] = -iforest.score_samples(scored.loc[ok, IFOREST_INPUTS].to_numpy())
    parts = []
    for _, g in scored.groupby("participant"):
        g = g.set_index("date")
        g["s_iforest"] = _smooth(g["iforest"], CFG)
        parts.append(g.reset_index())
    scored = pd.concat(parts, ignore_index=True)
    scored.to_parquet(out_dir / "scored_nights.parquet", index=False)

    by_pid = {pid: g.set_index("date") for pid, g in scored.groupby("participant")}
    split_pids = {s: [p for p in meta.loc[meta.split == s, "participant"] if p in by_pid] for s in ("dev", "test")}
    if args.dev_only:
        split_pids["test"] = []

    metrics = {"config": asdict(CFG), "budgets": BUDGETS, "detectors": {}, "split_sizes": {}}
    for s, pids in split_pids.items():
        metrics["split_sizes"][s] = {"participants": len(pids), "positives": int(sum(p in events for p in pids))}

    curve_rows = []
    for name in SCORES:
        col = f"s_{name}"
        dev_neg_scores = scored.loc[scored.participant.isin(dev_neg), col].dropna().to_numpy()
        grid = np.unique(np.quantile(dev_neg_scores, np.linspace(0.80, 0.9995, 120)))
        dev_points = []
        for thr in grid:
            dev_sum = summarize(results_at(by_pid, col, thr, events, split_pids["dev"]))
            test_sum = summarize(results_at(by_pid, col, thr, events, split_pids["test"]))
            dev_points.append((thr, dev_sum))
            for split, sm in (("dev", dev_sum), ("test", test_sum)):
                curve_rows.append({"detector": name, "split": split, "threshold": float(thr),
                                   "sensitivity": sm["sensitivity"],
                                   "false_alerts_per_30_nights": sm["false_alerts_per_30_nights"]})
        entry = {"label": NAMES[name], "operating_points": {}}
        for split in ("dev", "test"):
            pts = [r for r in curve_rows if r["detector"] == name and r["split"] == split]
            entry[f"mean_sensitivity_0.1_to_1_{split}"] = mean_sensitivity(pts)
        for budget in BUDGETS:
            ok_pts = [(t, sm) for t, sm in dev_points if sm["false_alerts_per_30_nights"] <= budget]
            thr = min(t for t, _ in ok_pts) if ok_pts else float(grid.max())
            dev_res = results_at(by_pid, col, thr, events, split_pids["dev"])
            test_res = results_at(by_pid, col, thr, events, split_pids["test"])
            chance = {}
            for split in ("dev", "test"):
                vals = [chance_hit_rate(by_pid[p], col, thr, events[p]) for p, r in
                        zip(split_pids[split], dev_res if split == "dev" else test_res, strict=True)
                        if r.positive and r.eligible]
                vals = [v for v in vals if not np.isnan(v)]
                chance[split] = float(np.mean(vals)) if vals else float("nan")
            entry["operating_points"][str(budget)] = {
                "chance_sensitivity": chance,
                "threshold": float(thr),
                "dev": summarize(dev_res),
                "test": {**summarize(test_res), **bootstrap_ci(test_res)},
            }
        metrics["detectors"][name] = entry
        print(name, json.dumps({b: (round(v["dev"]["sensitivity"], 3), round(v["test"]["sensitivity"], 3),
                                    round(v["test"]["false_alerts_per_30_nights"], 3))
                                for b, v in entry["operating_points"].items()}))

    # the published-style rule at its fixed threshold, no tuning
    fixed = {}
    for s, pids in split_pids.items():
        res = results_at(by_pid, "s_rule_delta", RULE_FIXED_BPM, events, pids)
        fixed[s] = {**summarize(res), **(bootstrap_ci(res) if s == "test" else {})}
    metrics["rule_fixed_4bpm"] = fixed
    print("fixed rule", json.dumps({k: round(v["sensitivity"], 3) for k, v in fixed.items()}),
          json.dumps({k: round(v["false_alerts_per_30_nights"], 3) for k, v in fixed.items()}))

    # pick the served detector on dev only
    served_budget = "0.5"
    best = max(SCORES, key=lambda n: metrics["detectors"][n]["mean_sensitivity_0.1_to_1_dev"])
    metrics["served"] = {"detector": best, "budget": float(served_budget),
                         "threshold": metrics["detectors"][best]["operating_points"][served_budget]["threshold"]}
    print("served detector:", metrics["served"])

    if args.dev_only:
        summary = {n: metrics["detectors"][n]["mean_sensitivity_0.1_to_1_dev"] for n in SCORES}
        (out_dir / "dev_summary.json").write_text(json.dumps({"config": asdict(CFG), "dev": summary}, indent=2))
        print("dev mean sensitivity", json.dumps({k: round(v, 3) for k, v in summary.items()}))
        return

    # per-device breakdown on test for the served detector
    thr = metrics["served"]["threshold"]
    dev_by = {}
    for grp in ("Fitbit", "NonFitbit"):
        pids = [p for p in split_pids["test"] if meta.set_index("participant").at[p, "device_group"] == grp]
        res = results_at(by_pid, f"s_{best}", thr, events, pids)
        dev_by[grp] = {**summarize(res), **bootstrap_ci(res)}
    metrics["served_by_device_test"] = dev_by
    per = pd.DataFrame([r.__dict__ for r in results_at(by_pid, f"s_{best}", thr, events, split_pids["test"])
                        if r.positive])
    per = per.merge(meta[["participant", "device_group", "device"]], on="participant")
    per.to_csv(out_dir / "test_positives_served.csv", index=False)

    pd.DataFrame(curve_rows).to_csv(out_dir / "curves.csv", index=False)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))

    # model artifact and drift reference (dev Fitbit nights from people without a label)
    ref_rows = scored[scored.participant.isin(dev_neg)].merge(
        feats[["participant", "date", *[c for c in DRIFT_FEATURES if c in feats]]],
        on=["participant", "date"], how="left")
    ref_rows = ref_rows[ref_rows.participant.map(meta.set_index("participant")["device_group"]) == "Fitbit"]
    reference = make_reference({f: ref_rows[f].to_numpy() for f in DRIFT_FEATURES})
    joblib.dump(iforest, model_dir / "iforest.joblib")
    card = {
        "version": "1.0.0",
        "detector": best,
        "threshold": metrics["served"]["threshold"],
        "false_alert_budget_per_30_nights": float(served_budget),
        "config": asdict(CFG),
        "trained_on": "dev split, Stanford COVID-19 Wearables Phase 2, Fitbit and Apple Watch",
        "drift_reference": reference,
    }
    (model_dir / "model.json").write_text(json.dumps(card, indent=2))
    print("done")


if __name__ == "__main__":
    main()
