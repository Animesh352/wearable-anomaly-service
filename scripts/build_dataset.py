"""Build the daily feature table from the Phase 2 zip without unpacking it.

Usage:
    python scripts/build_dataset.py --zip data/raw/COVID-19-Phase2-Wearables.zip \
        --out data/processed/daily_features.parquet --workers 4
"""

from __future__ import annotations

import argparse
import io
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from wearable_anomaly.features import daily_features

ROOT = "COVID-19-Phase2-Wearables/"


def _list_participants(zip_path: str) -> list[tuple[str, str]]:
    """Return (participant, device_group) pairs that have both HR and steps."""
    with zipfile.ZipFile(zip_path) as zf:
        names = {n for n in zf.namelist() if n.startswith(ROOT) and n.endswith(".csv")}
    pairs = []
    for name in sorted(names):
        parts = name[len(ROOT):].split("/")
        if len(parts) != 2:
            continue
        pid, fname = parts
        for group in ("Fitbit", "NonFitbit"):
            if fname == f"Orig_{group}_HR.csv" and f"{ROOT}{pid}/Orig_{group}_ST.csv" in names:
                pairs.append((pid, group))
    return pairs


def _read(zf: zipfile.ZipFile, name: str) -> pd.DataFrame:
    with zf.open(name) as fh:
        raw = fh.read()
    if not raw.strip():
        return pd.DataFrame()
    return pd.read_csv(io.BytesIO(raw))


def _process(args: tuple[str, str, str]) -> pd.DataFrame | None:
    try:
        return _process_unsafe(args)
    except Exception as exc:  # one bad export should not stop the whole build
        print(f"skipped {args[1]} {args[2]}: {type(exc).__name__}: {exc}", flush=True)
        return None


def _process_unsafe(args: tuple[str, str, str]) -> pd.DataFrame | None:
    zip_path, pid, group = args
    with zipfile.ZipFile(zip_path) as zf:
        hr = _read(zf, f"{ROOT}{pid}/Orig_{group}_HR.csv")
        st = _read(zf, f"{ROOT}{pid}/Orig_{group}_ST.csv")
    if hr.empty or "heartrate" not in hr:
        return None
    if "steps" not in st:
        # missing or failed export; without steps we cannot tell resting minutes apart
        return None
    device = "Fitbit"
    if group == "NonFitbit":
        device = str(hr["device"].mode().iloc[0]) if "device" in hr and not hr["device"].dropna().empty else "Other"
        st = st.rename(columns={"start_datetime": "datetime"})
    hr = hr.rename(columns={"datetime": "timestamp"})[["timestamp", "heartrate"]]
    st = st.rename(columns={"datetime": "timestamp"})[["timestamp", "steps"]]
    hr = hr.dropna()
    st = st.dropna()
    feats = daily_features(hr, st)
    if feats.empty:
        return None
    feats = feats.reset_index()
    feats.insert(0, "device", device)
    feats.insert(0, "device_group", group)
    feats.insert(0, "participant", pid)
    return feats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="process only the first N files (for testing)")
    args = ap.parse_args()

    pairs = _list_participants(args.zip)
    if args.limit:
        pairs = pairs[: args.limit]
    print(f"{len(pairs)} participant-device files")
    frames = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, res in enumerate(ex.map(_process, [(args.zip, p, g) for p, g in pairs], chunksize=4)):
            if res is not None:
                frames.append(res)
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(pairs)}", flush=True)
    out = pd.concat(frames, ignore_index=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.out, index=False)
    print(f"wrote {len(out)} rows for {out['participant'].nunique()} participants to {args.out}")


if __name__ == "__main__":
    main()
