"""Synthetic datasets with a known leak count, so detector recall can be measured.

Each generator returns (frame, truth). `truth` lists exactly which features leak
and how many rows were duplicated, shared or time-travelled, which is what makes
precision and recall measurable instead of argued.

The three injected feature leaks are the three that actually happen in practice:
a value recorded after the outcome, a target encoding computed over the whole
dataset (so test rows helped build it), and a unique row identifier.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ROWS_PER_ENTITY = 5


def make_dataset(
    n_entities: int = 800,
    n_honest: int = 8,
    seed: int = 0,
    inject_leaky_features: bool = True,
    duplicate_frac: float = 0.02,
    shared_entity_frac: float = 0.20,
    temporal_violation_frac: float = 0.05,
) -> tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(seed)
    n = n_entities * ROWS_PER_ENTITY

    X = rng.normal(size=(n, n_honest))
    entity_effect = np.repeat(rng.normal(0, 0.5, n_entities), ROWS_PER_ENTITY)
    logit = 0.55 * X[:, 0] + 0.45 * X[:, 1] - 0.40 * X[:, 2] + 0.25 * X[:, 3] + entity_effect
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)

    entity = np.repeat(np.array([f"e{i}" for i in range(n_entities)], dtype=object), ROWS_PER_ENTITY)
    frame = pd.DataFrame({f"honest_{i}": X[:, i] for i in range(n_honest)})
    frame["target"] = y
    frame["entity"] = entity

    truth = {"leaky_features": [], "n_duplicated_rows": 0, "n_shared_entities": 0,
             "n_temporal_violations": 0}

    if inject_leaky_features:
        # 1. Recorded after the outcome: a call duration, a discharge code, a refund flag.
        frame["post_outcome"] = y + rng.normal(0, 0.35, n)
        # 2. Target encoding computed over the whole frame, test rows included.
        rate = pd.Series(y).groupby(entity).transform("mean").values
        frame["entity_outcome_rate"] = rate + rng.normal(0, 0.05, n)
        # 3. A unique row identifier left in as a feature.
        frame["record_id"] = [f"rec-{i:05d}" for i in range(n)]
        truth["leaky_features"] = ["post_outcome", "entity_outcome_rate", "record_id"]

    # Split first, then build the time column from the split, so the only
    # cross-split contamination is the contamination injected on purpose.
    idx = rng.permutation(n)
    n_train = int(0.8 * n)
    train_idx, test_idx = idx[:n_train], idx[n_train:]
    frame["split"] = "train"
    frame.loc[test_idx, "split"] = "test"

    # Entities are split whole between the halves first, so a clean dataset has
    # no entity in both. Then `shared_entity_frac` of test rows are moved onto
    # train entities: the leakage a random row split produces by accident.
    ent_train = set(frame.loc[train_idx, "entity"])
    clean_rows = [i for i in test_idx if frame.at[i, "entity"] not in ent_train]
    moving = [i for i in test_idx if frame.at[i, "entity"] in ent_train]
    # Put the naturally-clean test rows back on entities of their own, then
    # inject the shared ones deliberately, so the count is exact.
    n_shared = int(shared_entity_frac * len(test_idx))
    donors = rng.choice(train_idx, size=n_shared, replace=False)
    ent = frame["entity"].values.copy()
    # Give every non-injected test row its own private entity id.
    for i in test_idx:
        ent[i] = f"te-{i}"
    ent[test_idx[:n_shared]] = ent[donors]
    frame["entity"] = ent
    truth["n_shared_entities"] = n_shared

    months = np.empty(n, dtype=object)
    train_months = pd.period_range("2019-01", "2019-12", freq="M").astype(str)
    test_months = pd.period_range("2020-01", "2020-06", freq="M").astype(str)
    months[train_idx] = rng.choice(train_months, size=len(train_idx))
    months[test_idx] = rng.choice(test_months, size=len(test_idx))
    n_viol = int(temporal_violation_frac * len(test_idx))
    months[test_idx[:n_viol]] = "2018-06"
    frame["month"] = months
    truth["n_temporal_violations"] = n_viol

    # Duplicates: copy train rows into the test half with features and label intact.
    n_dup = int(duplicate_frac * len(test_idx))
    if n_dup:
        src = rng.choice(train_idx, size=n_dup, replace=False)
        dst = rng.choice(test_idx, size=n_dup, replace=False)
        feature_cols = [c for c in frame.columns if c not in {"target", "split", "entity", "month"}]
        frame.loc[dst, feature_cols] = frame.loc[src, feature_cols].values
        frame.loc[dst, "target"] = frame.loc[src, "target"].values
        truth["n_duplicated_rows"] = n_dup

    return frame, truth


def clean_dataset(n_entities: int = 800, n_honest: int = 8, seed: int = 0) -> pd.DataFrame:
    """A dataset with no injected leak at all: the false-positive control."""
    frame, _ = make_dataset(
        n_entities=n_entities, n_honest=n_honest, seed=seed, inject_leaky_features=False,
        duplicate_frac=0.0, shared_entity_frac=0.0, temporal_violation_frac=0.0,
    )
    return frame
