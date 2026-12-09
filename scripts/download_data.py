"""Download the Stanford COVID-19 Wearables Phase 2 zip and check its checksum.

The file is about 5.5 GB. Labels (COVID-19 positive participants with test and
symptom onset dates) are already in data/labels/covid_positives.csv.

Usage:
    python scripts/download_data.py --out data/raw
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import urllib.request
from pathlib import Path

URL = "https://storage.googleapis.com/gbsc-gcp-project-ipop_public/COVID-19-Phase2/COVID-19-Phase2-Wearables.zip"
SHA256 = "c90b13146d3996b4d2159c4af31115b9ba2cb3c3fc2e15565b34c016ced9c994"
NAME = "COVID-19-Phase2-Wearables.zip"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dest = out / NAME
    if not dest.exists():
        print(f"downloading {URL}")
        tmp = dest.with_suffix(".part")
        with urllib.request.urlopen(URL) as resp, tmp.open("wb") as fh:
            shutil.copyfileobj(resp, fh, length=1 << 20)
        tmp.rename(dest)
    digest = sha256(dest)
    if digest != SHA256:
        raise SystemExit(f"checksum mismatch for {dest}: {digest}")
    print(f"ok: {dest}")


if __name__ == "__main__":
    main()
