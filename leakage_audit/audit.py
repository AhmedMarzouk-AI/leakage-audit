"""Run every detector over a frame and assemble one report."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import detectors as det
from .model import LogisticModel, auc, encode, permutation_importance


@dataclass
class AuditReport:
    findings: dict = field(default_factory=dict)
    flagged_features: list = field(default_factory=list)
    verdict: str = ""
    headline: str = ""

    def to_dict(self) -> dict:
        return {
            "verdict": self.verdict,
            "headline": self.headline,
            "flagged_features": self.flagged_features,
            "findings": self.findings,
        }

    def to_markdown(self) -> str:
        lines = ["| check | result |", "|---|---|"]
        f = self.findings
        if "duplicates" in f:
            d = f["duplicates"]
            lines.append(
                f"| exact duplicate rows | {d['n_duplicate_rows']} of {d['n_rows']} "
                f"({d['n_test_rows_duplicated_in_train']} test rows repeat a train row) |"
            )
        if "near_duplicates" in f:
            n = f["near_duplicates"]
            lines.append(
                f"| near-duplicate test rows | {n['n_near_pairs']} "
                f"({n['frac_test_near_train']:.2%}) within {n['radius_sd_per_feature']} SD |"
            )
        if "group_overlap" in f and "frac_test_rows_in_shared_group" in f["group_overlap"]:
            g = f["group_overlap"]
            lines.append(
                f"| entities shared train/test | {g['n_shared_groups']} groups, "
                f"{g['frac_test_rows_in_shared_group']:.2%} of test rows |"
            )
        if "temporal" in f and "frac_test_before_train_end" in f["temporal"]:
            t = f["temporal"]
            lines.append(
                f"| test rows older than train | {t['n_test_before_train_end']} "
                f"({t['frac_test_before_train_end']:.2%}) |"
            )
        if "group_target_leak" in f and f["group_target_leak"].get("flagged"):
            lines.append(f"| entity-constant label signal | {', '.join(f['group_target_leak']['flagged'])} |")
        if "identifiers" in f and f["identifiers"]["flagged"]:
            lines.append(f"| row-key features | {', '.join(f['identifiers']['flagged'])} |")
        if "univariate" in f:
            u = f["univariate"]
            top = list(u["scores"].items())[:3]
            shown = ", ".join(f"{k} {v}" for k, v in top)
            lines.append(f"| single-feature signal (null threshold {u['threshold']}, ceiling {u['ceiling']}) | {shown} |")
        if "model" in f:
            m = f["model"]
            lines.append(
                f"| model AUC with all features | {m['auc_with_all']} |"
            )
            lines.append(
                f"| model AUC without flagged features | {m['auc_without_flagged']} |"
            )
        return "\n".join(lines)


def audit_frame(
    frame: pd.DataFrame,
    target: str,
    features: list[str] | None = None,
    numeric: list[str] | None = None,
    categorical: list[str] | None = None,
    split_col: str | None = None,
    group_col: str | None = None,
    time_col: str | None = None,
    n_perm: int = 200,
    seed: int = 0,
    fit_model: bool = True,
) -> AuditReport:
    """Audit one dataframe. Every keyword is optional except the target."""
    if features is None:
        features = [c for c in frame.columns if c != target and c not in {split_col, group_col, time_col}]
    if numeric is None:
        numeric = [c for c in features if pd.api.types.is_numeric_dtype(frame[c])]
    if categorical is None:
        categorical = [c for c in features if c not in numeric]

    findings: dict = {}
    findings["duplicates"] = det.check_duplicates(frame, features, split_col)
    if split_col:
        findings["near_duplicates"] = det.check_near_duplicates(frame, numeric, split_col)
        findings["shift"] = det.check_shift(frame, numeric, categorical, split_col)
        if group_col:
            findings["group_overlap"] = det.check_group_overlap(frame, group_col, split_col)
        if time_col:
            findings["temporal"] = det.check_temporal(frame, time_col, split_col)

    univ = det.check_univariate(frame, numeric, categorical, target, n_perm=n_perm, seed=seed)
    findings["univariate"] = univ
    idents = det.check_identifiers(frame, features)
    findings["identifiers"] = idents
    flagged = list(univ["flagged"]) + list(idents["flagged"])
    if group_col and group_col in frame.columns:
        grp = det.check_group_target_leak(frame, group_col, numeric, target)
        findings["group_target_leak"] = grp
        flagged += list(grp["flagged"])

    if fit_model:
        keep_num = [c for c in numeric if c not in flagged]
        keep_cat = [c for c in categorical if c not in flagged]
        X_all, names_all = encode(frame, numeric, categorical)
        y = frame[target].astype(float).values
        model = LogisticModel(l2=1.0).fit(X_all, y)
        auc_all = auc(y, model.predict_proba(X_all))
        X_keep, _ = encode(frame, keep_num, keep_cat)
        if X_keep.shape[1] > 0:
            model_keep = LogisticModel(l2=1.0).fit(X_keep, y)
            auc_keep = auc(y, model_keep.predict_proba(X_keep))
        else:
            auc_keep = 0.5
        # Permutation importance on the full model, to see what dominates it.
        _, imp = permutation_importance(model, X_all, y, names_all, seed=seed, repeats=2)
        top = sorted(imp.items(), key=lambda kv: -kv[1])[:5]
        findings["model"] = {
            "auc_with_all": round(float(auc_all), 4),
            "auc_without_flagged": round(float(auc_keep), 4),
            "delta": round(float(auc_all - auc_keep), 4),
            "top_permutation_importance": [(k, round(v, 4)) for k, v in top],
        }
        # Permutation importance is reported, not thresholded: on clean data the
        # genuinely strongest honest feature can carry more than 0.10 AUC of
        # importance, so flagging on importance alone produces false positives.
        findings["model"]["importance_note"] = (
            "reported as context; flags come from the checks with an explicit threshold"
        )

    report = AuditReport(findings=findings, flagged_features=sorted(set(flagged)))
    n_leak_signals = sum(
        [
            findings["duplicates"]["n_test_rows_duplicated_in_train"] > 0,
            findings.get("group_overlap", {}).get("frac_test_rows_in_shared_group", 0) > 0.05,
            findings.get("temporal", {}).get("frac_test_before_train_end", 0) > 0,
            len(report.flagged_features) > 0,
        ]
    )
    report.verdict = "leakage found" if n_leak_signals else "no leakage signal above threshold"
    if report.flagged_features:
        report.headline = f"{len(report.flagged_features)} feature(s) separate the label too well: " + ", ".join(
            report.flagged_features
        )
    elif n_leak_signals:
        report.headline = "no single feature leaks, but the split itself does"
    else:
        report.headline = "nothing above the permutation threshold"
    return report
