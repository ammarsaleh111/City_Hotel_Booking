"""Verification test for the classification LDA workflow and saved pipeline reload."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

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
    build_cv_folds,
    build_split_assignments,
    run,
)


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


def write_mock_pca_outputs(pca_dir: Path, data: ClassificationData, cv_folds: int, seed: int) -> None:
    pca_dir.mkdir(parents=True, exist_ok=True)
    folds = build_cv_folds(data, cv_folds, seed)
    assignments = build_split_assignments(data.X_train, data.X_test, folds)
    assignments.to_csv(pca_dir / "split_assignments.csv", index=False)

    mock_rows = [
        {
            "variant": "Original",
            "representation_dim": 25,
            "cv_f1": 0.50,
            "cv_f1_std": 0.02,
            "mean_fold_fit_seconds": 0.02,
            "cv_wall_seconds": 0.20,
            "parameters": json.dumps({"model__C": 1.0, "model__class_weight": None}),
        },
        {
            "variant": "PCA",
            "representation_dim": 12,
            "cv_f1": 0.48,
            "cv_f1_std": 0.03,
            "mean_fold_fit_seconds": 0.03,
            "cv_wall_seconds": 0.25,
            "parameters": json.dumps({"model__C": 1.0, "model__class_weight": None}),
        },
    ]
    pd.DataFrame(mock_rows).to_csv(pca_dir / "comparison.csv", index=False)


class TestClassificationLDA(unittest.TestCase):
    def test_tuning_final_eval_and_pipeline_reload(self) -> None:
        data = make_synthetic_classification_data()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pca_dir = root / "pca"
            out_dir = root / "lda"
            artifact = root / "artifacts" / "lda_winner.joblib"
            write_mock_pca_outputs(pca_dir, data, cv_folds=3, seed=382)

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
            self.assertTrue((out_dir / "tuning" / "lda_search_trials.csv").exists())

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
            self.assertIn("test_f1", final_cmp.columns)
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
            pca_dir = root / "pca"
            write_mock_pca_outputs(pca_dir, data, cv_folds=3, seed=382)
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


if __name__ == "__main__":
    unittest.main()