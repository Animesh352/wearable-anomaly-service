"""Cross-validate the detectors over every participant.

The dev/test split in run_experiment.py leaves 29 eligible COVID-19 cases in
the test half, which gives wide intervals. Here every participant is held out
exactly once in a 5-fold split (stratified by label). In each fold the
isolation forest is refit and every threshold is picked on the training folds
only, using the same false alert budgets as before. Held-out results are then
pooled, so all eligible cases count toward the estimate.

The fold assignment is repeated with five different seeds to show how much the
pooled numbers move with the split. Repeat 0 is the one reported in the README.

Smoothing (3 nights) and baseline length (28 days) are kept at the values
picked on the dev half earlier, so people in the dev half helped choose them.

Usage (after run_experiment.py has written results/scored_nights.parquet):
    python scripts/cross_validate.py --labels data/labels/covid_positives.csv
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from wearable_anomaly.detectors import IFOREST_INPUTS, SCORES, DetectorConfig, _smooth
from wearable_anomaly.evaluation import (
    WINDOW_AFTER,
    WINDOW_BEFORE,
    bootstrap_ci,
    chance_hit_rate,
    episode_counts,
    evaluate_person,
    poisson_binomial_tail,
    summarize,
)

BUDGETS = [0.25, 0.5]
N_FOLDS = 5
N_REPEATS = 5
RULE_FIXED_BPM = 4.0
# combinations and trained models tried after the first cross-validation, scored the same way
EXTRA = ["and_rule_iforest", "and_rule_rhrz", "vote_all", "logreg", "gbm"]
CANDIDATES = [*SCORES, *EXTRA]
SUPERVISED_INPUTS = [*IFOREST_INPUTS, "rule_delta", "rhr_z", "cusum", "multi_z",
                     "s_rule_delta", "s_rhr_z", "s_cusum", "s_multi_z"]
CLEAR_DAYS = 30  # nights this close to a case's window are left out of training


def assign_folds(meta: pd.DataFrame, repeat: int, k: int = N_FOLDS) -> pd.Series:
    """Hash-ordered round robin within each label group, so every fold gets a fair share of cases."""
    out = {}
    for _, grp in meta.groupby("positive"):
        keys = sorted(grp["participant"],
                      key=lambda p: hashlib.sha256(f"cv{repeat}:{p}".encode()).hexdigest())
        for i, pid in enumerate(keys):
            out[pid] = i % k
    return meta["participant"].map(out)


def percentile_of(train_vals: np.ndarray, values: pd.Series) -> pd.Series:
    """Map scores to their percentile among training-fold nights from people without a label."""
    ref = np.sort(train_vals[~np.isnan(train_vals)])
    v = values.to_numpy(dtype=float)
    out = np.searchsorted(ref, v, side="right") / len(ref)
    return pd.Series(np.where(np.isnan(v), np.nan, out), index=values.index)


def night_labels(scored: pd.DataFrame, events: dict) -> pd.Series:
    """1 for nights in a case's detection window, 0 for nights well away from any case, NaN in between."""
    ev = scored["participant"].map(events)
    offset = (scored["date"] - ev).dt.days
    y = pd.Series(0.0, index=scored.index)
    in_win = offset.between(-WINDOW_BEFORE, WINDOW_AFTER)
    near = offset.between(-WINDOW_BEFORE - CLEAR_DAYS, WINDOW_AFTER + CLEAR_DAYS) & ~in_win
    y[in_win] = 1.0
    y[near] = np.nan
    return y


def make_model(kind: str):
    if kind == "gbm":
        return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                              min_samples_leaf=100, l2_regularization=1.0,
                                              class_weight="balanced", random_state=0)
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000))


def supervised_scores(scored: pd.DataFrame, y: pd.Series, rows_by_pid: dict, meta: pd.DataFrame,
                      train_pids: list, test_pids: list, kind: str, repeat: int) -> pd.Series:
    """Out-of-fold scores for training people (inner 4-fold) and final-model scores for held-out people.

    Thresholds are picked from the out-of-fold scores, so the training people are never scored by a
    model that saw their own nights.
    """
    usable = scored["s_rule_delta"].notna()
    out = pd.Series(np.nan, index=scored.index)

    def rows(pids):
        idx = np.concatenate([rows_by_pid[p] for p in pids])
        return idx[usable.to_numpy()[idx]]

    def fit_predict(fit_pids, pred_pids):
        fit_idx = rows(fit_pids)
        fit_idx = fit_idx[y.to_numpy()[fit_idx] == y.to_numpy()[fit_idx]]  # drop NaN labels
        model = make_model(kind).fit(scored.loc[fit_idx, SUPERVISED_INPUTS].to_numpy(), y[fit_idx].to_numpy())
        pred_idx = rows(pred_pids)
        out[pred_idx] = model.predict_proba(scored.loc[pred_idx, SUPERVISED_INPUTS].to_numpy())[:, 1]

    sub = meta[meta["participant"].isin(set(train_pids))].reset_index(drop=True)
    inner = dict(zip(sub["participant"], assign_folds(sub, 100 + repeat, k=4), strict=True))
    for k in range(4):
        fit_predict([p for p in train_pids if inner[p] != k], [p for p in train_pids if inner[p] == k])
    fit_predict(train_pids, test_pids)
    return out


def smooth_by_person(scored: pd.DataFrame, column: str, cfg: DetectorConfig) -> pd.Series:
    parts = []
    for _, g in scored.groupby("participant", sort=False):
        parts.append(_smooth(g.set_index("date")[column], cfg).set_axis(g.index))
    return pd.concat(parts).reindex(scored.index)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--labels", default="data/labels/covid_positives.csv")
    ap.add_argument("--repeats", type=int, default=N_REPEATS)
    args = ap.parse_args()
    res_dir = Path(args.results)
    cfg = DetectorConfig()

    scored = pd.read_parquet(res_dir / "scored_nights.parquet")
    scored["date"] = pd.to_datetime(scored["date"])
    scored = scored.sort_values(["participant", "date"]).reset_index(drop=True)
    meta = pd.read_csv(res_dir / "participants.csv")
    meta = meta[meta["participant"].isin(set(scored["participant"]))].reset_index(drop=True)
    labels = pd.read_csv(args.labels, parse_dates=["test_date", "symptom_onset"])
    labels["event_date"] = labels["symptom_onset"].fillna(labels["test_date"])
    events = dict(zip(labels["participant"], labels["event_date"], strict=True))

    labels_by_night = night_labels(scored, events)
    rows_by_pid = {pid: idx.to_numpy() for pid, idx in scored.groupby("participant").groups.items()}
    neg_pids = meta.loc[~meta.positive, "participant"].tolist()
    pos_pids = meta.loc[meta.positive, "participant"].tolist()

    report = {"folds": N_FOLDS, "repeats": args.repeats, "budgets": BUDGETS, "config": cfg.__dict__,
              "participants": len(meta), "positives": len(pos_pids), "detectors": {}}
    repeat_rows = []
    pooled_people = []

    for repeat in range(args.repeats):
        meta["fold"] = assign_folds(meta, repeat)
        fold_of = dict(zip(meta["participant"], meta["fold"], strict=True))
        held = {(n, b): [] for n in CANDIDATES for b in BUDGETS}
        chosen = {(n, b): [] for n in CANDIDATES for b in BUDGETS}

        for fold in range(N_FOLDS):
            train_neg = [p for p in neg_pids if fold_of[p] != fold]
            test_pids = [p for p in meta["participant"] if fold_of[p] == fold]

            # refit the isolation forest on training-fold people without a label
            train_rows = np.concatenate([rows_by_pid[p] for p in train_neg])
            fit = scored.loc[train_rows, IFOREST_INPUTS].dropna()
            fit = fit.sample(n=min(len(fit), 200_000), random_state=fold)
            forest = IsolationForest(n_estimators=200, max_samples=256, random_state=0).fit(fit.to_numpy())
            ok = scored[IFOREST_INPUTS].notna().all(axis=1)
            raw = pd.Series(np.nan, index=scored.index)
            raw[ok] = -forest.score_samples(scored.loc[ok, IFOREST_INPUTS].to_numpy())
            scored["iforest_cv"] = raw
            scored["s_iforest_cv"] = smooth_by_person(scored, "iforest_cv", cfg)
            columns = {n: f"s_{n}" for n in SCORES}
            columns["iforest"] = "s_iforest_cv"

            # agreement: both detectors high relative to training-fold nights without a label
            pct = {n: percentile_of(scored.loc[train_rows, c].to_numpy(dtype=float), scored[c])
                   for n, c in columns.items()}
            scored["cv_and_rule_iforest"] = np.minimum(pct["rule_delta"], pct["iforest"])
            scored["cv_and_rule_rhrz"] = np.minimum(pct["rule_delta"], pct["rhr_z"])
            scored["cv_vote_all"] = pd.concat(pct.values(), axis=1).mean(axis=1, skipna=False)
            for n in ("and_rule_iforest", "and_rule_rhrz", "vote_all"):
                columns[n] = f"cv_{n}"

            # trained models: nights in a case's window against nights from everyone else
            train_pids = [p for p in meta["participant"] if fold_of[p] != fold]
            for kind in ("logreg", "gbm"):
                scored[f"raw_{kind}"] = supervised_scores(scored, labels_by_night, rows_by_pid, meta,
                                                          train_pids, test_pids, kind, repeat)
                scored[f"cv_{kind}"] = smooth_by_person(scored, f"raw_{kind}", cfg)
                columns[kind] = f"cv_{kind}"

            for name in CANDIDATES:
                col = columns[name]
                train_vals = scored.loc[train_rows, col].dropna().to_numpy()
                grid = np.unique(np.quantile(train_vals, np.linspace(0.80, 0.9995, 120)))
                eps = np.zeros(len(grid))
                nights = 0
                for p in train_neg:
                    g = scored.loc[rows_by_pid[p], ["date", col]].dropna()
                    eps += episode_counts(g["date"].to_numpy(), g[col].to_numpy(), grid)
                    nights += len(g)
                fa = 30.0 * eps / nights
                for budget in BUDGETS:
                    ok_idx = np.flatnonzero(fa <= budget)
                    thr = float(grid[ok_idx].min()) if len(ok_idx) else float(grid.max())
                    chosen[(name, budget)].append(thr)
                    for p in test_pids:
                        g = scored.loc[rows_by_pid[p], ["date", col]].set_index("date")
                        g.attrs["participant"] = p
                        r = evaluate_person(g, col, thr, events.get(p))
                        chance = float("nan")
                        if repeat == 0 and r.positive and r.eligible:
                            chance = chance_hit_rate(g, col, thr, events[p])
                        held[(name, budget)].append((r, chance, fold, thr))
            print(f"repeat {repeat} fold {fold} done", flush=True)

        for (name, budget), items in held.items():
            results = [r for r, *_ in items]
            sm = summarize(results)
            repeat_rows.append({"repeat": repeat, "detector": name, "budget": budget,
                                "detected": sm["positives_detected"], "eligible": sm["positives_eligible"],
                                "sensitivity": sm["sensitivity"],
                                "false_alerts_per_30_nights": sm["false_alerts_per_30_nights"]})
            if repeat != 0:
                continue
            probs = np.array([c for r, c, *_ in items if r.positive and r.eligible and not np.isnan(c)])
            observed = sum(r.detected for r, c, *_ in items if r.positive and r.eligible and not np.isnan(c))
            entry = report["detectors"].setdefault(name, {"operating_points": {}})
            entry["operating_points"][str(budget)] = {
                **sm,
                **bootstrap_ci(results),
                "chance_sensitivity": float(probs.mean()) if len(probs) else float("nan"),
                "expected_by_chance": float(probs.sum()),
                "p_value_vs_chance": poisson_binomial_tail(probs, observed),
                "thresholds_by_fold": chosen[(name, budget)],
            }
            for r, c, fold, thr in items:
                if r.positive:
                    pooled_people.append({"detector": name, "budget": budget, "fold": fold, "threshold": thr,
                                          **r.__dict__, "chance": c})

    # the fixed 4 bpm rule needs no fitting, so it is scored on everyone
    fixed_res = []
    for p in meta["participant"]:
        g = scored.loc[rows_by_pid[p], ["date", "s_rule_delta"]].set_index("date")
        g.attrs["participant"] = p
        fixed_res.append(evaluate_person(g, "s_rule_delta", RULE_FIXED_BPM, events.get(p)))
    report["rule_fixed_4bpm"] = {**summarize(fixed_res), **bootstrap_ci(fixed_res)}

    reps = pd.DataFrame(repeat_rows)
    spread = reps.groupby(["detector", "budget"]).agg(
        sens_min=("sensitivity", "min"), sens_max=("sensitivity", "max"),
        fa_min=("false_alerts_per_30_nights", "min"), fa_max=("false_alerts_per_30_nights", "max"))
    for (name, budget), row in spread.iterrows():
        report["detectors"][name]["operating_points"][str(budget)]["across_repeats"] = row.to_dict()

    reps.to_csv(res_dir / "cv_repeats.csv", index=False)
    pd.DataFrame(pooled_people).to_csv(res_dir / "cv_positives.csv", index=False)
    (res_dir / "cv_metrics.json").write_text(json.dumps(report, indent=2, default=float))
    for name in CANDIDATES:
        op = report["detectors"][name]["operating_points"]["0.5"]
        print(f"{name:17s} {op['positives_detected']}/{op['positives_eligible']} "
              f"sens={op['sensitivity']:.3f} ci={[round(x, 3) for x in op['sensitivity_ci']]} "
              f"fa={op['false_alerts_per_30_nights']:.3f} chance={op['chance_sensitivity']:.3f} "
              f"p={op['p_value_vs_chance']:.4f}")


if __name__ == "__main__":
    main()
