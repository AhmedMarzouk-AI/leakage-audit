#!/usr/bin/env python3
"""The real-data case: UCI Bank Marketing, where one feature is a documented leak.

The audit is run without being told which feature to look for. The question is
whether it rediscovers `duration` on its own, and what that feature is worth in
test AUC.

Run scripts/download_data.py first. Writes results/case_study.json.
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from leakage_audit.audit import audit_frame
from leakage_audit.detectors import check_declared_post_outcome
from leakage_audit.model import LogisticModel, auc, fit_encoder, transform

NUMERIC = ["age", "balance", "day", "duration", "campaign", "pdays", "previous"]
CATEGORICAL = ["job", "marital", "education", "default", "housing", "loan", "contact", "month", "poutcome"]


def fit_eval(train, test, numeric, categorical, target="target"):
    params = fit_encoder(train, numeric, categorical)
    Xtr, _ = transform(train, params)
    Xte, _ = transform(test, params)
    model = LogisticModel(l2=1.0).fit(Xtr, train[target].astype(float).values)
    scores = model.predict_proba(Xte)
    return float(auc(test[target].astype(float).values, scores)), Xtr.shape[1]


def main() -> int:
    path = ROOT / "data" / "bank-full.csv"
    if not path.exists():
        print("run scripts/download_data.py first")
        return 1
    frame = pd.read_csv(path, sep=";")
    frame["target"] = (frame["y"] == "yes").astype(int)
    frame = frame.drop(columns=["y"])
    frame["row_order"] = np.arange(len(frame))
    frame["order_date"] = pd.Timestamp("2008-05-05") + pd.to_timedelta(frame["row_order"], unit="D")

    # The file is ordered by contact date, so the last fifth is genuinely later.
    n_train = int(0.8 * len(frame))
    frame["split"] = "test"
    frame.loc[frame.index[:n_train], "split"] = "train"

    report = audit_frame(
        frame,
        "target",
        features=NUMERIC + CATEGORICAL,
        numeric=NUMERIC,
        categorical=CATEGORICAL,
        split_col="split",
        time_col="order_date",
        n_perm=200,
        seed=0,
    )
    flagged = report.flagged_features

    train = frame[frame["split"] == "train"]
    test = frame[frame["split"] == "test"]

    auc_all, n_cols_all = fit_eval(train, test, NUMERIC, CATEGORICAL)
    auc_no_flagged, _ = fit_eval(
        train, test,
        [c for c in NUMERIC if c not in flagged],
        [c for c in CATEGORICAL if c not in flagged],
    )
    auc_no_duration, _ = fit_eval(
        train, test, [c for c in NUMERIC if c != "duration"], CATEGORICAL
    )

    # Same models on a random split, to separate "leak" from "time".
    rng = np.random.default_rng(0)
    order = rng.permutation(len(frame))
    rand = frame.iloc[order].copy()
    rand["split"] = "test"
    rand.loc[rand.index[: int(0.8 * len(rand))], "split"] = "train"
    rtrain, rtest = rand[rand["split"] == "train"], rand[rand["split"] == "test"]
    auc_rand_all, _ = fit_eval(rtrain, rtest, NUMERIC, CATEGORICAL)
    auc_rand_no_duration, _ = fit_eval(
        rtrain, rtest, [c for c in NUMERIC if c != "duration"], CATEGORICAL
    )

    y = test["target"].values
    duration_auc = max(
        auc(y, test["duration"].values), 1 - auc(y, test["duration"].values)
    )

    declared = check_declared_post_outcome(
        frame, "target", ["duration"], NUMERIC, CATEGORICAL
    )

    summary = {
        "declared_post_outcome": declared,
        "dataset": "UCI Bank Marketing (bank-full.csv), dataset 222",
        "n_rows": int(len(frame)),
        "n_features": len(NUMERIC) + len(CATEGORICAL),
        "positive_rate": round(float(frame["target"].mean()), 4),
        "split": "chronological 80/20 by row order (rows are ordered by contact date)",
        "flagged_features": flagged,
        "univariate": {
            "threshold": report.findings["univariate"]["threshold"],
            "ceiling": report.findings["univariate"]["ceiling"],
            "top_scores": dict(list(report.findings["univariate"]["scores"].items())[:6]),
        },
        "temporal": report.findings["temporal"],
        "shift_max_ks": report.findings["shift"]["max_ks"],
        "auc_chronological_all_features": round(auc_all, 4),
        "auc_chronological_without_flagged": round(auc_no_flagged, 4),
        "auc_chronological_without_duration_only": round(auc_no_duration, 4),
        "auc_random_all_features": round(auc_rand_all, 4),
        "auc_random_without_duration_only": round(auc_rand_no_duration, 4),
        "duration_univariate_auc_on_test": round(float(duration_auc), 4),
        "n_model_columns": n_cols_all,
        "report_markdown": report.to_markdown(),
        "cost_of_leak_chronological": round(auc_all - auc_no_duration, 4),
        "cost_of_leak_random": round(auc_rand_all - auc_rand_no_duration, 4),
        "cost_of_random_split": round(auc_rand_all - auc_all, 4),
    }
    out = ROOT / "results" / "case_study.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))

    print(f"rows {summary['n_rows']}  features {summary['n_features']}  positive {summary['positive_rate']:.1%}")
    print(f"flagged: {flagged}")
    print(f"univariate threshold {summary['univariate']['threshold']}  ceiling {summary['univariate']['ceiling']}")
    print("top scores:", summary["univariate"]["top_scores"])
    print(f"AUC chronological  all {summary['auc_chronological_all_features']:.3f}"
          f"  without flagged {summary['auc_chronological_without_flagged']:.3f}"
          f"  without duration only {summary['auc_chronological_without_duration_only']:.3f}")
    print(f"AUC random split   all {summary['auc_random_all_features']:.3f}"
          f"  without duration {summary['auc_random_without_duration_only']:.3f}")
    print(f"duration alone, test AUC {summary['duration_univariate_auc_on_test']:.3f}")
    print(f"declared post-outcome check: {declared['per_feature']}")
    print(f"leak costs {summary['cost_of_leak_random']:.3f} AUC on a random split, "
          f"{summary['cost_of_leak_chronological']:.3f} chronological; "
          f"the random split itself is worth {summary['cost_of_random_split']:.3f}")
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
