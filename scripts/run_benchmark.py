#!/usr/bin/env python3
"""Measure the detectors against synthetic data whose leaks are known.

Two questions, both answered with counts rather than adjectives:
  recall  - when a leak is injected, does the detector find it?
  precision - when nothing is injected, does any detector fire?

Writes results/benchmark.json.
"""

from __future__ import annotations

import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from leakage_audit.audit import audit_frame
from leakage_audit.synthetic import clean_dataset, make_dataset

N_SEEDS = 20
N_PERM = 200
OUT = pathlib.Path(__file__).resolve().parents[1] / "results" / "benchmark.json"


def main() -> int:
    started = time.time()
    leaky_runs = []
    clean_runs = []

    for seed in range(N_SEEDS):
        frame, truth = make_dataset(seed=seed)
        report = audit_frame(
            frame, "target", split_col="split", group_col="entity", time_col="month",
            n_perm=N_PERM, seed=seed,
        )
        flagged = set(report.flagged_features)
        injected = set(truth["leaky_features"])
        honest = {c for c in frame.columns if c.startswith("honest_")}
        f = report.findings
        leaky_runs.append({
            "seed": seed,
            "injected": sorted(injected),
            "flagged": sorted(flagged),
            "true_positives": sorted(injected & flagged),
            "false_positives": sorted(flagged - injected),
            "missed": sorted(injected - flagged),
            "group_r2": f["group_target_leak"]["entity_r2"],
            "duplicates_reported": f["duplicates"]["n_test_rows_duplicated_in_train"],
            "duplicates_injected": truth["n_duplicated_rows"],
            "shared_group_frac_reported": f["group_overlap"]["frac_test_rows_in_shared_group"],
            "temporal_frac_reported": f["temporal"]["frac_test_before_train_end"],
            "auc_with_all": f["model"]["auc_with_all"],
            "auc_without_flagged": f["model"]["auc_without_flagged"],
        })

    for seed in range(N_SEEDS):
        frame = clean_dataset(seed=1000 + seed)
        report = audit_frame(
            frame, "target", split_col="split", group_col="entity", time_col="month",
            n_perm=N_PERM, seed=seed,
        )
        f = report.findings
        clean_runs.append({
            "seed": 1000 + seed,
            "flagged_features": report.flagged_features,
            "duplicates_reported": f["duplicates"]["n_test_rows_duplicated_in_train"],
            "shared_group_frac_reported": f["group_overlap"]["frac_test_rows_in_shared_group"],
            "temporal_frac_reported": f["temporal"]["frac_test_before_train_end"],
        })

    tp = sum(len(r["true_positives"]) for r in leaky_runs)
    fp = sum(len(r["false_positives"]) for r in leaky_runs)
    fn = sum(len(r["missed"]) for r in leaky_runs)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    per_feature = {}
    for r in leaky_runs:
        for name in r["injected"]:
            per_feature.setdefault(name, {"runs": 0, "found": 0})
            per_feature[name]["runs"] += 1
            per_feature[name]["found"] += int(name in r["flagged"])

    summary = {
        "n_seeds_leaky": N_SEEDS,
        "n_seeds_clean": N_SEEDS,
        "n_permutations": N_PERM,
        "feature_precision": round(precision, 4),
        "feature_recall": round(recall, 4),
        "true_positives": tp,
        "false_positives": fp,
        "missed": fn,
        "per_injected_feature": {
            k: {"found_in_runs": v["found"], "of_runs": v["runs"]} for k, v in per_feature.items()
        },
        "duplicate_count_exact": sum(
            1 for r in leaky_runs if r["duplicates_reported"] == r["duplicates_injected"]
        ),
        "group_overlap_reported_mean": round(
            sum(r["shared_group_frac_reported"] for r in leaky_runs) / len(leaky_runs), 4
        ),
        "temporal_reported_mean": round(
            sum(r["temporal_frac_reported"] for r in leaky_runs) / len(leaky_runs), 4
        ),
        "auc_with_all_mean": round(sum(r["auc_with_all"] for r in leaky_runs) / len(leaky_runs), 4),
        "auc_without_flagged_mean": round(
            sum(r["auc_without_flagged"] for r in leaky_runs) / len(leaky_runs), 4
        ),
        "clean_runs_with_any_flag": sum(1 for r in clean_runs if r["flagged_features"]),
        "clean_false_flags_total": sum(len(r["flagged_features"]) for r in clean_runs),
        "clean_structural_false_alarms": sum(
            1
            for r in clean_runs
            if r["duplicates_reported"] or r["shared_group_frac_reported"] or r["temporal_frac_reported"]
        ),
        "runtime_seconds": round(time.time() - started, 1),
        "leaky_runs": leaky_runs,
        "clean_runs": clean_runs,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=2))

    print(f"seeds: {N_SEEDS} leaky, {N_SEEDS} clean; permutations per screen: {N_PERM}")
    print(f"feature-level precision {precision:.3f}  recall {recall:.3f}  ({tp} found, {fp} false, {fn} missed)")
    print("per injected feature:", json.dumps(summary["per_injected_feature"]))
    print(f"duplicate count exact in {summary['duplicate_count_exact']}/{N_SEEDS} leaky runs")
    print(f"group overlap reported {summary['group_overlap_reported_mean']:.3f} (injected 0.20)")
    print(f"temporal violation reported {summary['temporal_reported_mean']:.3f} (injected 0.05)")
    print(f"AUC with all {summary['auc_with_all_mean']:.3f} -> without flagged {summary['auc_without_flagged_mean']:.3f}")
    print(f"clean runs with any flag: {summary['clean_runs_with_any_flag']}/{N_SEEDS}; "
          f"structural false alarms: {summary['clean_structural_false_alarms']}/{N_SEEDS}")
    print(f"runtime {summary['runtime_seconds']}s -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
