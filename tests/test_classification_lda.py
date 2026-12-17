"""Verification test for the classification LDA workflow and saved pipeline reload."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline

import joblib
import numpy as np
import pandas as pd

from src.classification.preprocessing import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    ClassificationData,
    build_classification_pipeline,
    build_classification_preprocessor,
    predictor_groups,
)
from src.tuning.classification.lda import (
    build_variant_pipeline,
    run,
)
from src.tuning.pca_experiment import run_classification_pca
from src.tuning.shared import compare_pipelines, write_report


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
    def test_engineered_feature_views_fit_and_predict(self) -> None:
        data = make_synthetic_classification_data()
        data.X_train["ArrivalDateMonth"] = "January"
        data.X_test["ArrivalDateMonth"] = "January"
        for feature_view in ("enhanced", "log"):
            pipeline = build_classification_pipeline(
                LogisticRegression(max_iter=1000),
                feature_view=feature_view,
            )
            pipeline.fit(data.X_train, data.y_train)
            self.assertEqual(len(pipeline.predict(data.X_test)), len(data.X_test))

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
            self.assertEqual(len(trials), 18)
            self.assertEqual(set(trials["output_features"]), {1})
            self.assertIn("fold_3_average_precision", trials)
            self.assertEqual(trials["selected_for_representation"].sum(), 1)
            self.assertTrue((pca_dir / "search_trials.csv").exists())
            self.assertFalse((tuning_dir / "split_assignments.csv").exists())
            self.assertFalse((tuning_dir / "metadata.json").exists())
            self.assertFalse((tuning_dir / "lda_search_trials.csv").exists())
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

    def test_rejects_mismatched_pca_search_grid(self) -> None:
        data = make_synthetic_classification_data()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pca_dir = write_pca_reference(root / "pca", data)
            trials_path = pca_dir / "search_trials.csv"
            trials = pd.read_csv(trials_path)
            trials.loc[0, "parameters"] = '{"model__C": 777}'
            trials.to_csv(trials_path, index=False)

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
    def test_reports_only_comparison_and_search_trail(self) -> None:
        X = pd.DataFrame({"booking_feature": np.arange(30, dtype=float)})
        X_train = X.iloc[:24]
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
            write_report(path, report)
            self.assertEqual(len(pd.read_csv(path / "comparison.csv")), 4)
            self.assertEqual(len(pd.read_csv(path / "search_trials.csv")), 3)
            self.assertEqual(
                {file.name for file in path.iterdir()},
                {"comparison.csv", "search_trials.csv"},
            )


if __name__ == "__main__":
    unittest.main()