"""A small, dependency-light logistic regression plus the metrics the audit needs.

scikit-learn is deliberately not a dependency: the audit has to be readable by
someone who wants to check what it actually measures, and AUC / permutation
importance are short enough to implement directly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def auc(y_true, scores) -> float:
    """Rank (Mann-Whitney) AUC with tie handling. Returns 0.5 for a single class."""
    y = np.asarray(y_true).astype(float)
    s = np.asarray(scores).astype(float)
    n_pos = float((y == 1).sum())
    n_neg = float((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    uniq, first, counts = np.unique(s_sorted, return_index=True, return_counts=True)
    avg_rank = first + (counts - 1) / 2.0 + 1.0
    ranks = np.empty(len(s), dtype=float)
    ranks[order] = np.repeat(avg_rank, counts)
    rank_sum_pos = ranks[y == 1].sum()
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def ks_statistic(a, b) -> float:
    """Two-sample Kolmogorov-Smirnov statistic (no p-value)."""
    a = np.sort(np.asarray(a, dtype=float))
    b = np.sort(np.asarray(b, dtype=float))
    if len(a) == 0 or len(b) == 0:
        return 0.0
    grid = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, grid, side="right") / len(a)
    cdf_b = np.searchsorted(b, grid, side="right") / len(b)
    return float(np.max(np.abs(cdf_a - cdf_b)))


def fit_encoder(
    frame: pd.DataFrame,
    numeric: list[str],
    categorical: list[str],
    min_freq: float = 0.01,
    max_levels: int = 30,
) -> dict:
    """Learn the scaling and the level list on one frame, so a test frame reuses it.

    Levels rarer than `min_freq` and columns with more than `max_levels` levels
    are dropped rather than one-hot encoded: a 4,000-level id column would
    otherwise become a 4,000-column design matrix that fits nothing useful.
    """
    params: dict = {"numeric": {}, "categorical": {}}
    for c in numeric:
        v = pd.to_numeric(frame[c], errors="coerce").astype(float).values
        mu = float(np.nanmean(v))
        sd = float(np.nanstd(v))
        params["numeric"][c] = (mu, 1.0 if not np.isfinite(sd) or sd == 0 else sd)
    for c in categorical:
        series = frame[c].astype(str)
        freq = series.value_counts(normalize=True)
        levels = [lev for lev in freq.index if freq[lev] >= min_freq][:max_levels]
        if len(levels) >= 2:
            params["categorical"][c] = levels
    return params


def transform(frame: pd.DataFrame, params: dict):
    blocks, names = [], []
    for c, (mu, sd) in params["numeric"].items():
        v = pd.to_numeric(frame[c], errors="coerce").astype(float).values
        blocks.append(((v - mu) / sd).reshape(-1, 1))
        names.append(c)
    for c, levels in params["categorical"].items():
        series = frame[c].astype(str)
        for lev in levels[1:]:
            blocks.append((series.values == lev).astype(float).reshape(-1, 1))
            names.append(f"{c}={lev}")
    if not blocks:
        return np.zeros((len(frame), 0)), []
    X = np.nan_to_num(np.hstack(blocks), nan=0.0, posinf=0.0, neginf=0.0)
    return X, names


def encode(frame: pd.DataFrame, numeric: list[str], categorical: list[str], **kw):
    """Fit and apply in one step, for a frame that stands alone."""
    return transform(frame, fit_encoder(frame, numeric, categorical, **kw))


class LogisticModel:
    """L2-regularised logistic regression fitted with Newton steps (IRLS)."""

    def __init__(self, l2: float = 1.0, iters: int = 30, tol: float = 1e-8):
        self.l2 = l2
        self.iters = iters
        self.tol = tol
        self.coef_ = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        n, d = X.shape
        Xb = np.hstack([np.ones((n, 1)), X])
        w = np.zeros(d + 1)
        reg = np.eye(d + 1) * self.l2
        reg[0, 0] = 0.0
        for _ in range(self.iters):
            z = np.clip(Xb @ w, -30, 30)
            p = 1.0 / (1.0 + np.exp(-z))
            grad = Xb.T @ (p - y) + reg @ w
            W = p * (1 - p)
            H = (Xb * W[:, None]).T @ Xb + reg + 1e-9 * np.eye(d + 1)
            try:
                step = np.linalg.solve(H, grad)
            except np.linalg.LinAlgError:
                step = grad
            w -= step
            if np.max(np.abs(step)) < self.tol:
                break
        self.coef_ = w
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Xb = np.hstack([np.ones((X.shape[0], 1)), X])
        z = np.clip(Xb @ self.coef_, -30, 30)
        return 1.0 / (1.0 + np.exp(-z))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X) >= 0.5


def permutation_importance(model, X, y, names, seed: int = 0, repeats: int = 3):
    """AUC drop when each column is shuffled, averaged over `repeats` shuffles."""
    rng = np.random.default_rng(seed)
    base = auc(y, model.predict_proba(X))
    out = {}
    for j, name in enumerate(names):
        drops = []
        for _ in range(repeats):
            Xp = X.copy()
            rng.shuffle(Xp[:, j])
            drops.append(base - auc(y, model.predict_proba(Xp)))
        out[name] = float(np.mean(drops))
    return base, out
