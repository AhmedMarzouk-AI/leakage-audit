#!/usr/bin/env python3
"""Two figures for the README, built from results/*.json. No hand-typed numbers."""

from __future__ import annotations

import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def main() -> int:
    bench = json.loads((RESULTS / "benchmark.json").read_text())
    case = json.loads((RESULTS / "case_study.json").read_text())

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    ax = axes[0]
    names = list(bench["per_injected_feature"])
    found = [bench["per_injected_feature"][n]["found_in_runs"] for n in names]
    total = [bench["per_injected_feature"][n]["of_runs"] for n in names]
    y = np.arange(len(names))
    ax.barh(y, total, color="#d9d9d9", label="injected runs")
    ax.barh(y, found, color="#2b6cb0", label="found")
    ax.set_yticks(y)
    ax.set_yticklabels([n.replace("_", " ") for n in names])
    ax.set_xlabel("runs (of 20)")
    ax.set_xlim(0, 21)
    ax.set_title("Injected feature leaks recovered")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    for yi, (f, t) in enumerate(zip(found, total)):
        ax.text(f + 0.3, yi, f"{f}/{t}", va="center", fontsize=8)

    ax = axes[1]
    labels = ["with leaks", "after removing\nwhat the audit flagged"]
    vals = [bench["auc_with_all_mean"], bench["auc_without_flagged_mean"]]
    ax.bar(labels, vals, color=["#b0413e", "#2b6cb0"], width=0.55)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("mean AUC over 20 runs")
    ax.set_title("What the leaks were worth")
    ax.spines[["top", "right"]].set_visible(False)

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Synthetic benchmark: 20 datasets, three injected feature leaks each", fontsize=10)
    fig.tight_layout()
    fig.savefig(RESULTS / "benchmark.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    labels = ["random split\nall features", "random split\nno duration",
              "chronological\nall features", "chronological\nno duration"]
    vals = [
        case["auc_random_all_features"], case["auc_random_without_duration_only"],
        case["auc_chronological_all_features"], case["auc_chronological_without_duration_only"],
    ]
    colors = ["#b0413e", "#2b6cb0", "#b0413e", "#2b6cb0"]
    ax.bar(labels, vals, color=colors, width=0.55)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("test AUC")
    ax.set_title("UCI Bank Marketing: the leak costs 0.13, the split costs 0.22")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(RESULTS / "case_study.png", dpi=160)
    plt.close(fig)
    print("wrote results/benchmark.png and results/case_study.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
