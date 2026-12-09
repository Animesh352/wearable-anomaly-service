"""Draw the README charts from the saved results. Every number comes from results/.

Usage:
    python scripts/make_figures.py --results results --labels data/labels/covid_positives.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
ORDER = ["rule_delta", "rhr_z", "cusum", "multi_z", "iforest"]
SHORT = {"rule_delta": "Overnight rule", "rhr_z": "Resting HR z-score", "cusum": "CUSUM",
         "multi_z": "Mean of z-scores", "iforest": "Isolation forest"}

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "figure.dpi": 150,
})


def operating_curves(res: Path, figs: Path) -> None:
    curves = pd.read_csv(res / "curves.csv")
    metrics = json.loads((res / "metrics.json").read_text())
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for color, name in zip(COLORS, ORDER, strict=True):
        c = curves[(curves.detector == name) & (curves.split == "test")].sort_values("false_alerts_per_30_nights")
        best = c.groupby("false_alerts_per_30_nights")["sensitivity"].max().reset_index()
        best["sensitivity"] = best["sensitivity"].cummax()
        ax.step(best.false_alerts_per_30_nights, best.sensitivity, where="post", color=color, lw=2,
                label=SHORT[name])
        op = metrics["detectors"][name]["operating_points"]["0.5"]["test"]
        ax.plot(op["false_alerts_per_30_nights"], op["sensitivity"], "o", ms=8, color=color,
                mec="white", mew=2, zorder=5)
    fx = metrics["rule_fixed_4bpm"]["test"]
    ax.plot(fx["false_alerts_per_30_nights"], fx["sensitivity"], "D", ms=8, color=INK, mec="white", mew=2)
    ax.annotate("fixed 4 bpm rule", (fx["false_alerts_per_30_nights"], fx["sensitivity"]),
                xytext=(-10, 10), textcoords="offset points", ha="right", color=INK)
    ax.set_xlim(0, 1.6)
    ax.set_ylim(0, 1)
    ax.set_xlabel("False alert episodes per 30 nights (people without a COVID-19 label)")
    ax.set_ylabel("Share of COVID-19 cases detected")
    ax.set_title("Held-out test split: detection against false alerts\n"
                 "Dots: thresholds picked on the dev split for 0.5 false alerts per 30 nights",
                 loc="left", fontsize=10, color=INK)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(figs / "operating_curves.png")
    plt.close(fig)


def score_around_event(res: Path, labels: pd.DataFrame, figs: Path) -> None:
    metrics = json.loads((res / "metrics.json").read_text())
    det, thr = metrics["served"]["detector"], metrics["served"]["threshold"]
    meta = pd.read_csv(res / "participants.csv")
    scored = pd.read_parquet(res / "scored_nights.parquet", columns=["participant", "date", f"s_{det}"])
    test = meta[meta.split == "test"]
    pos = scored[scored.participant.isin(test[test.positive].participant)].merge(
        labels[["participant", "event_date"]], on="participant")
    pos["day"] = (pos["date"] - pos["event_date"]).dt.days
    pos = pos[pos.day.between(-42, 21)]
    g = pos.groupby("day")[f"s_{det}"]
    q = pd.DataFrame({"median": g.median(), "q25": g.quantile(0.25), "q75": g.quantile(0.75), "n": g.size()})
    q = q[q.n >= 10]
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ax.fill_between(q.index, q.q25, q.q75, color=COLORS[0], alpha=0.18, lw=0, label="25th to 75th percentile")
    ax.plot(q.index, q["median"], color=COLORS[0], lw=2, label="median")
    ax.axhline(thr, color=COLORS[1], lw=1.5, ls="--")
    ax.text(21, thr + 0.3, f"alert threshold ({thr:.1f} bpm)", color=INK, ha="right")
    ax.axvspan(-14, 7, color=MUTED, alpha=0.08, lw=0)
    ax.text(-13.5, ax.get_ylim()[1] * 0.92, "counted window", color=MUTED)
    ax.axvline(0, color=INK, lw=1)
    ax.set_xlabel("Days from symptom onset (or test date when onset is unknown)")
    ax.set_ylabel("Night resting HR above\nlong-run median (bpm, 3-night mean)")
    ax.set_title(f"Test split COVID-19 cases (n={test.positive.sum()}): the typical case rises about 2 bpm "
                 "near onset,\nso only the stronger responses cross the alert threshold",
                 loc="left", fontsize=10, color=INK)
    ax.legend(frameon=False, loc="lower left", ncols=2)
    fig.tight_layout()
    fig.savefig(figs / "score_around_onset.png")
    plt.close(fig)


def drift_chart(res: Path, figs: Path) -> None:
    drift = json.loads((res / "drift_by_device.json").read_text())
    labels = list(drift)
    feats = list(next(iter(drift.values()))["features"])
    nice = {f: f.replace("z_", "z: ").replace("_", " ") for f in feats}
    y = np.arange(len(feats))
    fig, ax = plt.subplots(figsize=(7.2, 5.3))
    h = 0.38
    for i, (lab, color) in enumerate(zip(labels, [COLORS[0], COLORS[1]], strict=True)):
        vals = [max(drift[lab]["features"][f]["psi"] or 0, 1e-4) for f in feats]
        ax.barh(y + (i - 0.5) * h, vals, height=h - 0.04, color=color, label=f"{lab} ({drift[lab]['nights']:,} nights)")
    ax.set_xscale("log")
    for x, txt, ha in ((0.1, "moderate 0.1 ", "right"), (0.25, " 0.25 large", "left")):
        ax.axvline(x, color=MUTED, ls="--", lw=1)
        ax.text(x, -0.9, txt, color=MUTED, ha=ha, va="bottom")
    ax.set_yticks(y, [nice[f] for f in feats])
    ax.set_ylim(len(feats) - 0.5, -1.4)
    ax.set_xlabel("Population stability index against dev-split Fitbit nights (log scale)", labelpad=4)
    ax.set_title("Drift check: a new device type moves the raw inputs, not the personal z-scores",
                 loc="left", fontsize=10, color=INK)
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.4, -0.14), ncols=1)
    fig.tight_layout()
    fig.savefig(figs / "drift_by_device.png")
    plt.close(fig)


def cv_chart(res: Path, figs: Path) -> None:
    cv = json.loads((res / "cv_metrics.json").read_text())
    budgets = [str(b) for b in cv["budgets"]]
    fig, axes = plt.subplots(1, len(budgets), figsize=(7.6, 3.6), sharey=True)
    ys = np.arange(len(ORDER))[::-1]
    for ax, budget in zip(axes, budgets, strict=True):
        for y, color, name in zip(ys, COLORS, ORDER, strict=True):
            op = cv["detectors"][name]["operating_points"][budget]
            lo, hi = op["sensitivity_ci"]
            ax.plot([lo, hi], [y, y], color=color, lw=2, solid_capstyle="round")
            ax.plot(op["sensitivity"], y, "o", ms=8, color=color, mec="white", mew=2, zorder=5)
            ax.plot(op["chance_sensitivity"], y, "|", ms=14, mew=2.5, color=INK, zorder=6)
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.6, len(ORDER) - 0.4)
        ax.grid(axis="y", visible=False)
        ax.set_title(f"{float(budget):g} false alerts per 30 nights", loc="left", fontsize=10, color=INK)
        ax.set_xlabel("Share of COVID-19 cases detected")
    axes[0].set_yticks(ys, [SHORT[n] for n in ORDER])
    n = cv["detectors"][ORDER[0]]["operating_points"][budgets[0]]["positives_eligible"]
    fig.suptitle(f"5-fold cross-validation, all {n} eligible cases pooled. "
                 "Dot and bar: sensitivity with 95% CI. Black tick: chance.",
                 x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(figs / "cv_sensitivity.png")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--labels", default="data/labels/covid_positives.csv")
    args = ap.parse_args()
    res = Path(args.results)
    figs = res / "figures"
    figs.mkdir(exist_ok=True)
    labels = pd.read_csv(args.labels, parse_dates=["test_date", "symptom_onset"])
    labels["event_date"] = labels["symptom_onset"].fillna(labels["test_date"])
    operating_curves(res, figs)
    score_around_event(res, labels, figs)
    drift_chart(res, figs)
    if (res / "cv_metrics.json").exists():
        cv_chart(res, figs)
    print("figures written to", figs)


if __name__ == "__main__":
    main()
