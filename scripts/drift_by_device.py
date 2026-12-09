"""Check the drift monitor on a real shift: the reference is dev-split Fitbit nights,
compared with held-out Fitbit nights (no shift expected) and held-out Apple Watch
and other HealthKit nights (a different sensor and sampling rate).

Usage:
    python scripts/drift_by_device.py --results results --features data/processed/daily_features.parquet \
        --model models/model.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from wearable_anomaly.drift import drift_report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--features", default="data/processed/daily_features.parquet")
    ap.add_argument("--model", default="models/model.json")
    args = ap.parse_args()
    res = Path(args.results)
    reference = json.loads(Path(args.model).read_text())["drift_reference"]
    meta = pd.read_csv(res / "participants.csv")
    scored = pd.read_parquet(res / "scored_nights.parquet")
    feats = pd.read_parquet(args.features)
    feats["date"] = pd.to_datetime(feats["date"])
    feat_cols = [c for c in reference if not c.startswith("z_")]
    nights = scored.merge(feats[["participant", "date", *feat_cols]], on=["participant", "date"], how="left").merge(
        meta[["participant", "split", "device_group"]], on="participant")
    test = nights[nights.split == "test"]
    out = {}
    for group, label in (("Fitbit", "held-out Fitbit"), ("NonFitbit", "held-out Apple Watch and other")):
        sub = test[test.device_group == group]
        rep = drift_report(reference, {k: sub[k].to_numpy() for k in reference})
        out[label] = {"nights": int(len(sub)), **rep}
        print(label, rep["status"], {k: v["psi"] for k, v in rep["features"].items()})
    (res / "drift_by_device.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
