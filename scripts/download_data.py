#!/usr/bin/env python3
"""Fetch the UCI Bank Marketing file into data/. Not vendored: 4.6 MB of CSV."""

from __future__ import annotations

import io
import pathlib
import sys
import urllib.request
import zipfile

URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00222/bank.zip"
OUT = pathlib.Path(__file__).resolve().parents[1] / "data" / "bank-full.csv"


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        print(f"already present: {OUT}")
        return 0
    print(f"downloading {URL}")
    with urllib.request.urlopen(URL, timeout=120) as response:
        blob = response.read()
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        with zf.open("bank-full.csv") as src:
            OUT.write_bytes(src.read())
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
