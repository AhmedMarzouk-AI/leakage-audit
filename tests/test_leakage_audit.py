"""Run with: python -m unittest discover -s tests -v"""

from __future__ import annotations

import pathlib
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from leakage_audit.audit import audit_frame
from leakage_audit.detectors import check_duplicates, check_temporal
from leakage_audit.model import LogisticModel, auc, encode, fit_encoder, transform
from leakage_audit.synthetic import clean_dataset, make_dataset


class TestAuc(unittest.TestCase):
    def test_perfect_and_inverted(self):
        y = np.array([0, 0, 1, 1])
        self.assertAlmostEqual(auc(y, [0.1, 0.2, 0.8, 0.9]), 1.0)
        self.assertAlmostEqual(auc(y, [0.9, 0.8, 0.2, 0.1]), 0.0)

    def test_ties_are_half_credit(self):
        y = np.array([0, 1, 0, 1])
        self.assertAlmostEqual(auc(y, [0.5, 0.5, 0.5, 0.5]), 0.5)

    def test_single_class(self):
        self.assertAlmostEqual(auc(np.zeros(5), np.arange(5)), 0.5)


class TestDetectors(unittest.TestCase):
    def test_duplicates_found(self):
        frame, truth = make_dataset(seed=3, duplicate_frac=0.05)
        features = [c for c in frame.columns if c.startswith("honest_")]
        found = check_duplicates(frame, features, split_col="split")
        self.assertEqual(found["n_test_rows_duplicated_in_train"], truth["n_duplicated_rows"])

    def test_temporal_reversal_detected(self):
        frame = pd.DataFrame({
            "x": range(6),
            "split": ["train", "train", "train", "test", "test", "test"],
            "t": pd.to_datetime(["2020-01-01", "2020-02-01", "2020-03-01",
                                 "2019-01-01", "2020-04-01", "2020-05-01"]),
        })
        out = check_temporal(frame, "t", "split")
        self.assertEqual(out["n_test_before_train_end"], 1)


class TestAudit(unittest.TestCase):
    def test_injected_leaks_are_flagged(self):
        frame, truth = make_dataset(seed=0)
        report = audit_frame(frame, "target", split_col="split", group_col="entity",
                             time_col="month", n_perm=60)
        for name in truth["leaky_features"]:
            self.assertIn(name, report.flagged_features)

    def test_clean_data_is_quiet(self):
        frame = clean_dataset(seed=2)
        report = audit_frame(frame, "target", split_col="split", group_col="entity",
                             time_col="month", n_perm=60)
        self.assertEqual(report.flagged_features, [])
        self.assertEqual(report.verdict, "no leakage signal above threshold")


class TestEncoder(unittest.TestCase):
    def test_test_frame_with_unseen_level_keeps_columns(self):
        train = pd.DataFrame({"n": [1.0, 2.0, 3.0, 4.0], "c": ["a", "b", "a", "b"]})
        test = pd.DataFrame({"n": [5.0, 6.0], "c": ["a", "z"]})
        params = fit_encoder(train, ["n"], ["c"], min_freq=0.0)
        Xtr, names = transform(train, params)
        Xte, names2 = transform(test, params)
        self.assertEqual(names, names2)
        self.assertEqual(Xtr.shape[1], Xte.shape[1])


class TestModel(unittest.TestCase):
    def test_separable_data_fits(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(500, 3))
        y = (X[:, 0] + X[:, 1] > 0).astype(float)
        model = LogisticModel(l2=0.1).fit(X, y)
        self.assertGreater(auc(y, model.predict_proba(X)), 0.9)


if __name__ == "__main__":
    unittest.main()
