"""Command line: audit a CSV and print the report.

    python -m leakage_audit.cli --csv data/bank-full.csv --target y --split-col split
"""

from __future__ import annotations

import argparse
import json
import sys

import pandas as pd

from .audit import audit_frame


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="leakage_audit", description="Audit a CSV for leakage.")
    p.add_argument("--csv", required=True)
    p.add_argument("--sep", default=",")
    p.add_argument("--target", required=True)
    p.add_argument("--split-col", default=None)
    p.add_argument("--group-col", default=None)
    p.add_argument("--time-col", default=None)
    p.add_argument("--numeric", default=None, help="comma separated; inferred when omitted")
    p.add_argument("--categorical", default=None, help="comma separated; inferred when omitted")
    p.add_argument("--permutations", type=int, default=200)
    p.add_argument("--json-out", default=None)
    args = p.parse_args(argv)

    frame = pd.read_csv(args.csv, sep=args.sep)
    numeric = args.numeric.split(",") if args.numeric else None
    categorical = args.categorical.split(",") if args.categorical else None

    report = audit_frame(
        frame,
        args.target,
        numeric=numeric,
        categorical=categorical,
        split_col=args.split_col,
        group_col=args.group_col,
        time_col=args.time_col,
        n_perm=args.permutations,
    )
    print(report.verdict.upper())
    print(report.headline)
    print()
    print(report.to_markdown())
    if args.json_out:
        with open(args.json_out, "w") as fh:
            json.dump(report.to_dict(), fh, indent=2)
        print(f"\nwrote {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
