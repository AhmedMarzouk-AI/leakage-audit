"""The individual checks. Each one takes a frame and returns plain numbers.

Nothing here decides whether a dataset is "leaky"; each check reports what it
measured and where its own threshold came from, and `audit.py` assembles the
verdict. That separation is the point: a detector that hides its threshold
cannot be argued with.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import cKDTree

from .model import auc, ks_statistic


def _split(frame: pd.DataFrame, split_col: str | None):
    if split_col is None or split_col not in frame.columns:
        return None, None
    mask = frame[split_col].astype(str).str.lower()
    train = frame[mask.isin(["train", "tr", "0"])]
    test = frame[mask.isin(["test", "val", "validation", "1"])]
    if len(train) == 0 or len(test) == 0:
        return None, None
    return train, test


def check_duplicates(frame: pd.DataFrame, features: list[str], split_col: str | None = None) -> dict:
    """Exact duplicate feature rows, overall and across the split boundary."""
    cols = [c for c in features if c in frame.columns]
    keyed = frame[cols].astype(str).agg("|".join, axis=1)
    counts = keyed.value_counts()
    dup_rows = int((counts[counts > 1]).sum() - (counts > 1).sum())

    train, test = _split(frame, split_col)
    cross = 0
    if train is not None:
        train_keys = set(keyed.loc[train.index])
        cross = int(keyed.loc[test.index].isin(train_keys).sum())

    return {
        "detector": "duplicate_rows",
        "n_rows": int(len(frame)),
        "n_duplicate_rows": dup_rows,
        "n_test_rows_duplicated_in_train": cross,
        "frac_test_duplicated_in_train": round(cross / max(1, len(test)) if test is not None else 0.0, 4),
    }


def check_near_duplicates(
    frame: pd.DataFrame,
    numeric: list[str],
    split_col: str | None = None,
    radius: float = 0.10,
) -> dict:
    """Count test rows with a train row inside `radius` in z-scored feature space.

    Distance is Euclidean over standardised numerics divided by sqrt(d), so the
    radius reads as "average standard deviations apart per feature".
    """
    train, test = _split(frame, split_col)
    if train is None or not numeric:
        return {"detector": "near_duplicates", "n_near_pairs": 0, "frac_test_near_train": 0.0}

    X = frame[numeric].apply(pd.to_numeric, errors="coerce").astype(float)
    mu, sd = X.mean(), X.std(ddof=0).replace(0, 1.0)
    Z = ((X - mu) / sd).fillna(0.0).values
    d = max(1, Z.shape[1])
    scale = np.sqrt(d)

    tree = cKDTree(Z[train.index])
    dist, _ = tree.query(Z[test.index], k=1)
    hits = dist / scale <= radius
    return {
        "detector": "near_duplicates",
        "radius_sd_per_feature": radius,
        "n_near_pairs": int(hits.sum()),
        "frac_test_near_train": round(float(hits.mean()), 4),
    }


def check_group_overlap(frame: pd.DataFrame, group_col: str, split_col: str) -> dict:
    """How much of the test set shares an entity (patient, user, customer) with train."""
    train, test = _split(frame, split_col)
    if train is None:
        return {"detector": "group_overlap", "error": "no split column"}
    tr_groups = set(train[group_col].astype(str))
    te_groups = test[group_col].astype(str)
    shared_rows = int(te_groups.isin(tr_groups).sum())
    return {
        "detector": "group_overlap",
        "n_train_groups": len(tr_groups),
        "n_test_groups": int(te_groups.nunique()),
        "n_shared_groups": int(len(set(te_groups) & tr_groups)),
        "frac_test_rows_in_shared_group": round(shared_rows / max(1, len(test)), 4),
    }


def check_temporal(frame: pd.DataFrame, time_col: str, split_col: str) -> dict:
    """Rows in test that are older than the newest train row: the split runs backwards."""
    train, test = _split(frame, split_col)
    if train is None:
        return {"detector": "temporal", "error": "no split column"}
    t = pd.to_datetime(frame[time_col], errors="coerce")
    tr_t, te_t = t.loc[train.index].dropna(), t.loc[test.index].dropna()
    if len(tr_t) == 0 or len(te_t) == 0:
        return {"detector": "temporal", "error": "unparsable timestamps"}
    cutoff = tr_t.max()
    before = int((te_t < cutoff).sum())
    return {
        "detector": "temporal",
        "train_last": str(cutoff.date()),
        "test_first": str(te_t.min().date()),
        "test_last": str(te_t.max().date()),
        "n_test_before_train_end": before,
        "frac_test_before_train_end": round(before / len(te_t), 4),
        "overlap_days": int(max(0, (min(cutoff, te_t.max()) - max(tr_t.min(), te_t.min())).days)),
    }


def _univariate_scores(frame: pd.DataFrame, numeric: list[str], categorical: list[str], y: np.ndarray) -> dict:
    """Per-feature label separation: AUC for numerics, target-rate AUC for categories."""
    scores: dict[str, float] = {}
    for c in numeric:
        v = pd.to_numeric(frame[c], errors="coerce").astype(float).fillna(frame[c].median())
        a = auc(y, v)
        scores[c] = max(a, 1.0 - a)  # direction-agnostic: a feature that separates either way leaks
    for c in categorical:
        s = frame[c].astype(str)
        if s.nunique() > 0.5 * len(s):
            continue  # an identifier, screened by check_identifiers instead
        rates = pd.Series(y).groupby(s.values).mean()
        mapped = s.map(rates).astype(float).values
        a = auc(y, mapped)
        scores[c] = max(a, 1.0 - a)
    return scores


def check_identifiers(frame: pd.DataFrame, features: list[str]) -> dict:
    """Row identifiers left in as features: strings that are (nearly) unique per row."""
    ratios = {}
    flagged = []
    n = len(frame)
    for c in features:
        s = frame[c]
        ratio = s.nunique(dropna=False) / max(1, n)
        ratios[c] = round(float(ratio), 4)
        if ratio > 0.50 and not pd.api.types.is_numeric_dtype(s):
            flagged.append(c)
    return {"detector": "identifier_like", "unique_ratio": ratios, "flagged": sorted(flagged)}


def check_group_target_leak(
    frame: pd.DataFrame, group_col: str, numeric: list[str], target: str, r2_threshold: float = 0.90
) -> dict:
    """Features that are almost constant inside an entity but track the label.

    A target encoding computed before the split looks exactly like this: the
    value is the entity's mean outcome, so it carries the answer for every row
    of that entity, test rows included. Entity R-squared is the tell.
    """
    if group_col not in frame.columns:
        return {"detector": "group_target_leak", "error": "no group column"}
    y = frame[target].astype(float)
    codes = frame[group_col].astype(str)
    total_var = y.var(ddof=0)
    rows = []
    for c in numeric:
        v = pd.to_numeric(frame[c], errors="coerce").astype(float)
        within = v.groupby(codes.values).transform("mean")
        ss_within = float(((v - within) ** 2).sum())
        ss_total = float(((v - v.mean()) ** 2).sum())
        r2 = 1.0 - ss_within / ss_total if ss_total > 0 else 0.0
        rows.append((c, round(r2, 4)))
    flagged = [c for c, r2 in rows if r2 >= r2_threshold]
    return {
        "detector": "group_target_leak",
        "entity_r2": dict(sorted(rows, key=lambda kv: -kv[1])),
        "flagged": sorted(flagged),
        "r2_threshold": r2_threshold,
    }


def check_univariate(
    frame: pd.DataFrame,
    numeric: list[str],
    categorical: list[str],
    target: str,
    n_perm: int = 200,
    seed: int = 0,
    quantile: float = 0.995,
) -> dict:
    """Flag features that separate the label better than any honest feature could.

    The threshold is not a constant. It is the `quantile` point of the largest
    single-feature score seen when the labels are shuffled `n_perm` times, so it
    adapts to sample size and to how many features are screened.
    """
    y = frame[target].astype(float).values
    observed = _univariate_scores(frame, numeric, categorical, y)
    rng = np.random.default_rng(seed)
    null_max = np.empty(n_perm)
    for i in range(n_perm):
        y_perm = rng.permutation(y)
        null_max[i] = max(_univariate_scores(frame, numeric, categorical, y_perm).values())
    threshold = float(np.quantile(null_max, quantile))
    ceiling = 0.85  # no honest single feature should separate a label this cleanly
    strong = sorted([f for f, s in observed.items() if s >= ceiling], key=lambda f: -observed[f])
    elevated = sorted(
        [f for f, s in observed.items() if threshold < s < ceiling], key=lambda f: -observed[f]
    )
    return {
        "detector": "univariate_signal",
        "n_permutations": n_perm,
        "null_quantile": quantile,
        "threshold": round(threshold, 4),
        "ceiling": ceiling,
        "null_max_median": round(float(np.median(null_max)), 4),
        "scores": {k: round(v, 4) for k, v in sorted(observed.items(), key=lambda kv: -kv[1])},
        "flagged": strong,
        "elevated_but_plausible": elevated,
    }


def check_shift(
    frame: pd.DataFrame, numeric: list[str], categorical: list[str], split_col: str
) -> dict:
    """Train/test distribution divergence. Reported next to leakage, never as leakage."""
    train, test = _split(frame, split_col)
    if train is None:
        return {"detector": "shift", "error": "no split column"}
    ks = {}
    for c in numeric:
        a = pd.to_numeric(train[c], errors="coerce").dropna().values
        b = pd.to_numeric(test[c], errors="coerce").dropna().values
        ks[c] = round(ks_statistic(a, b), 4)
    chi = {}
    for c in categorical:
        table = pd.crosstab(frame[c].astype(str), frame[split_col].astype(str))
        if table.shape[0] < 2 or table.shape[1] < 2:
            continue
        _, p, _, _ = stats.chi2_contingency(table.values)
        chi[c] = float(f"{p:.3g}")
    return {
        "detector": "shift",
        "ks_by_feature": dict(sorted(ks.items(), key=lambda kv: -kv[1])),
        "chi2_p_by_categorical": chi,
        "median_ks": round(float(np.median(list(ks.values()))) if ks else 0.0, 4),
        "max_ks": round(float(max(ks.values())) if ks else 0.0, 4),
    }


def check_declared_post_outcome(
    frame: pd.DataFrame,
    target: str,
    declared: list[str],
    numeric: list[str],
    categorical: list[str],
) -> dict:
    """Measure what a feature you already know is unavailable at prediction time is worth.

    This is the one check that does not guess. It takes the caller's domain
    knowledge ("duration is only known after the call") and reports the price of
    keeping it, so the argument is about a number instead of a principle.
    """
    from .model import LogisticModel, auc, encode

    y = frame[target].astype(float).values
    X_all, _ = encode(frame, numeric, categorical)
    base = auc(y, LogisticModel(l2=1.0).fit(X_all, y).predict_proba(X_all))
    rows = {}
    for c in declared:
        if c in numeric:
            num, cat = [x for x in numeric if x != c], categorical
            v = pd.to_numeric(frame[c], errors="coerce").astype(float).fillna(0.0).values
            uni = auc(y, v)
            uni = max(uni, 1 - uni)
        else:
            num, cat = numeric, [x for x in categorical if x != c]
            uni = float("nan")
        X_drop, _ = encode(frame, num, cat)
        dropped = auc(y, LogisticModel(l2=1.0).fit(X_drop, y).predict_proba(X_drop))
        rows[c] = {
            "univariate_auc": None if uni != uni else round(float(uni), 4),
            "in_sample_auc_without_it": round(float(dropped), 4),
            "in_sample_auc_cost": round(float(base - dropped), 4),
        }
    return {
        "detector": "declared_post_outcome",
        "in_sample_auc_with_all": round(float(base), 4),
        "per_feature": rows,
        "note": "in-sample deltas; the honest out-of-sample cost is measured separately",
    }
