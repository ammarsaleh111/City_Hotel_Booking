"""Verification test for the classification LDA workflow and saved pipeline reload."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline

import joblib
import numpy as np
import pandas as pd

from src.classification.preprocessing import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    ClassificationData,
    build_classification_preprocessor,
    predictor_groups,
)
from src.tuning.classification.lda import (
    build_variant_pipeline,
    run,
)
from src.tuning.pca_experiment import run_classification_pca
from src.tuning.shared import build_split_assignments, compare_pipelines, write_report


def make_synthetic_classification_data(n_rows: int = 120, seed: int = 382) -> ClassificationData:
    rng = np.random.default_rng(seed)
    data = {}
    for col in NUMERIC_FEATURES:
        data[col] = rng.uniform(0, 50, size=n_rows).astype("float64")
    for col in CATEGORICAL_FEATURES:
        data[col] = rng.choice(["A", "B", "C"], size=n_rows).astype(object)
    X = pd.DataFrame(data)
    # Create a linearly separable signal so LDA produces strong non-trivial F1.
    logits = 0.08 * X["LeadTime"] - 0.05 * X["TotalGuests"] - 1.0
    y = pd.Series((logits > 0).astype(int), name="IsCanceled")

    split = int(n_rows * 0.8)
    X_train, X_test = X.iloc[:split].copy(), X.iloc[split:].copy()
    y_train, y_test = y.iloc[:split].copy(), y.iloc[split:].copy()
    return ClassificationData(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        groups_train=predictor_groups(X_train),
        preprocessor=build_classification_preprocessor(),
    )


def write_pca_reference(root: Path, data: ClassificationData) -> Path:
    run_classification_pca(data=data, output_dir=root)
    return root / "classification"


class TestClassificationLDA(unittest.TestCase):
    def test_tuning_final_eval_and_pipeline_reload(self) -> None:
        data = make_synthetic_classification_data()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pca_dir = write_pca_reference(root / "pca", data)
            out_dir = root / "lda"
            artifact = root / "artifacts" / "lda_winner.joblib"

            # 1. Tuning-only run: holdout must stay unscored, no artifact written.
            tuning_cmp = run(
                cv_folds=3,
                seed=382,
                pca_dir=pca_dir,
                evaluate_test=False,
                output_dir=out_dir,
                artifact_path=artifact,
                data=data,
            )
            self.assertEqual(len(tuning_cmp), 3)
            self.assertEqual(set(tuning_cmp["variant"]), {"Original", "PCA", "LDA"})
            self.assertNotIn("test_f1", tuning_cmp.columns)
            self.assertFalse(artifact.exists())
            tuning_dir = out_dir / "tuning"
            trials = pd.read_csv(tuning_dir / "search_trials.csv")
            self.assertEqual(len(trials), 10)
            self.assertEqual(set(trials["output_features"]), {1})
            self.assertIn("fold_3_average_precision", trials)
            self.assertEqual(trials["selected_for_representation"].sum(), 1)
            self.assertTrue((tuning_dir / "lda_search_trials.csv").exists())
            pd.testing.assert_frame_equal(
                pd.read_csv(tuning_dir / "split_assignments.csv"),
                pd.read_csv(pca_dir / "split_assignments.csv"),
            )
            pca_row = tuning_cmp.loc[tuning_cmp["variant"].eq("PCA")].iloc[0]
            rebuilt = build_variant_pipeline("PCA", pca_row["parameters"], seed=382)
            self.assertEqual(rebuilt.named_steps["reduce"].svd_solver, "full")
            self.assertEqual(
                rebuilt.named_steps["reduce"].n_components,
                json.loads(pca_row["parameters"])["reduce__n_components"],
            )

            # 2. Final evaluation run: scores holdout and saves reloadable pipeline.
            final_cmp = run(
                cv_folds=3,
                seed=382,
                pca_dir=pca_dir,
                evaluate_test=True,
                output_dir=out_dir,
                artifact_path=artifact,
                data=data,
            )
            self.assertEqual(final_cmp["test_f1"].notna().sum(), 1)
            self.assertTrue(artifact.exists())

            reloaded = joblib.load(artifact)
            preds = reloaded.predict(data.X_test)
            probs = reloaded.predict_proba(data.X_test)
            self.assertEqual(len(preds), len(data.X_test))
            self.assertEqual(probs.shape, (len(data.X_test), 2))

    def test_rejects_mismatched_pca_folds(self) -> None:
        data = make_synthetic_classification_data()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pca_dir = write_pca_reference(root / "pca", data)
            # Corrupt one validation fold in saved PCA assignments.
            splits = pd.read_csv(pca_dir / "split_assignments.csv")
            train_idx = splits.index[splits["split"] == "train"][0]
            splits.loc[train_idx, "validation_fold"] = 99
            splits.to_csv(pca_dir / "split_assignments.csv", index=False)

            with self.assertRaises(ValueError):
                run(
                    cv_folds=3,
                    seed=382,
                    pca_dir=pca_dir,
                    evaluate_test=False,
                    output_dir=root / "lda",
                    artifact_path=root / "winner.joblib",
                    data=data,
                )


class TestSharedExperimentReports(unittest.TestCase):
    def test_reports_regression_grid_candidates_and_split_metadata(self) -> None:
        X = pd.DataFrame({"booking_feature": np.arange(30, dtype=float)})
        X_train, X_test = X.iloc[:24], X.iloc[24:]
        y_train = 2 * X_train["booking_feature"] + 1
        folds = list(KFold(n_splits=3).split(X_train))
        report = compare_pipelines(
            {name: Pipeline([("model", Ridge())]) for name in ("ridge", "ridge_random")},
            {name: {"model__alpha": [0.01, 1.0]} for name in ("ridge", "ridge_random")},
            {"ridge"}, X_train, y_train, folds,
            {"mae": "neg_mean_absolute_error"}, "mae",
            search_iterations=1, seed=382, jobs=1,
        )
        self.assertEqual(report.trials.groupby("strategy").size().to_dict(), {"grid": 2, "randomized": 1})
        self.assertTrue(report.trials["fold_3_mae"].ge(0).all())
        self.assertEqual(report.comparison.iloc[0]["version"], "tuned")

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            write_report(path, report, X_train, X_test, folds, {"test_evaluated": False})
            self.assertEqual(len(pd.read_csv(path / "comparison.csv")), 4)
            self.assertEqual(len(pd.read_csv(path / "search_trials.csv")), 3)
            assignments = pd.read_csv(path / "split_assignments.csv")
            self.assertEqual(set(assignments.loc[assignments["split"].eq("train"), "validation_fold"]), {1, 2, 3})
            self.assertTrue(assignments.loc[assignments["split"].eq("holdout"), "validation_fold"].isna().all())
            manifest = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["features"], ["booking_feature"])
            self.assertFalse(manifest["test_evaluated"])

    def test_rejects_duplicate_or_missing_validation_membership(self) -> None:
        X = pd.DataFrame({"booking_feature": np.arange(5)})
        X_train, X_test = X.iloc[:4], X.iloc[4:]
        with self.assertRaisesRegex(ValueError, "more than one"):
            build_split_assignments(X_train, X_test, [(None, [0, 1]), (None, [1, 2, 3])])
        with self.assertRaisesRegex(ValueError, "Every training row"):
            build_split_assignments(X_train, X_test, [(None, [0, 1]), (None, [2])])


if __name__ == "__main__":
    unittest.main()