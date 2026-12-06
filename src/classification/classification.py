

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.pipeline import Pipeline

from src.classification.models import build_baseline_models
from src.classification.preprocessing import (
    SEED,
    ClassificationData,
    build_classification_preprocessor,
    prepare_classification_data,
)
from src.data.loader import load_data



ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = ROOT / "outputs" / "classification" / "baseline"

SELECTION_METRIC = "f1"

SCORING = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
}



def build_pipeline(model) -> Pipeline:

    return Pipeline([
        ("preprocessor", build_classification_preprocessor()),
        ("model", model),
    ])



def build_cv_folds(
    data: ClassificationData,
    cv_folds: int,
    seed: int,
) -> list:

    if cv_folds < 2:
        raise ValueError("cv_folds must be at least 2")

    if np.unique(data.groups_train).size < cv_folds:
        raise ValueError(
            "Not enough distinct booking profiles for the requested folds"
        )

    splitter = StratifiedGroupKFold(
        n_splits=cv_folds,
        shuffle=True,
        random_state=seed,
    )

    folds = list(
        splitter.split(
            data.X_train,
            data.y_train,
            groups=data.groups_train,
        )
    )

    # Every training and validation fold must contain both classes.
    for fold_number, (train_idx, validation_idx) in enumerate(folds, start=1):

        if (
            data.y_train.iloc[train_idx].nunique() != 2
            or data.y_train.iloc[validation_idx].nunique() != 2
        ):
            raise ValueError(
                f"Fold {fold_number} does not contain both classes. "
                "Try a different fold count."
            )

    return folds


#evaluation for models
def evaluate_baseline(
    model_name: str,
    model,
    data: ClassificationData,
    folds: list,
    jobs: int,
) -> tuple[dict, list[dict]]:

    print(f"\nEvaluating baseline: {model_name}", flush=True)

    pipeline = build_pipeline(model)

    scores = cross_validate(
        estimator=pipeline,
        X=data.X_train,
        y=data.y_train,
        scoring=SCORING,
        cv=folds,
        n_jobs=jobs,
        error_score="raise",
        return_train_score=False,
    )

    summary = {
        "model": model_name,
        "version": "baseline",
        "mean_fit_seconds": float(scores["fit_time"].mean()),
        "mean_score_seconds": float(scores["score_time"].mean()),
        "parameters": json.dumps(
            model.get_params(deep=False),
            sort_keys=True,
            default=str,
        ),
    }

    fold_results = []

    for metric in SCORING:

        values = np.asarray(
            scores[f"test_{metric}"],
            dtype=float,
        )

        # Mean performance across folds.
        summary[f"cv_{metric}_mean"] = float(values.mean())

        # Performance variation across folds.
        summary[f"cv_{metric}_std"] = float(values.std())

    for fold_number in range(len(folds)):

        fold_result = {
            "model": model_name,
            "fold": fold_number + 1,
            "fit_seconds": float(scores["fit_time"][fold_number]),
            "score_seconds": float(scores["score_time"][fold_number]),
        }

        for metric in SCORING:

            fold_result[metric] = float(
                scores[f"test_{metric}"][fold_number]
            )

        fold_results.append(fold_result)

    print(
        f"{model_name} | "
        f"F1: {summary['cv_f1_mean']:.4f} | "
        f"Recall: {summary['cv_recall_mean']:.4f} | "
        f"Precision: {summary['cv_precision_mean']:.4f}",
        flush=True,
    )

    return summary, fold_results



def save_baseline_results(
    comparison: pd.DataFrame,
    fold_scores: pd.DataFrame,
    data: ClassificationData,
    folds: list,
    seed: int,
    cv_folds: int,
) -> None:

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    comparison.to_csv(
        OUTPUT_DIR / "baseline_comparison_classification.csv",
        index=False,
    )

   
    validation_fold = np.zeros(len(data.X_train), dtype=int)

    for number, (_, validation_idx) in enumerate(folds, start=1):
        validation_fold[validation_idx] = number

    train_assignments = pd.DataFrame({
        "prepared_row": data.X_train.index,
        "split": "train",
        "validation_fold": validation_fold,
    })

    holdout_assignments = pd.DataFrame({
        "prepared_row": data.X_test.index,
        "split": "holdout",
        "validation_fold": pd.NA,
    })

    assignments = pd.concat(
        [train_assignments, holdout_assignments],
        ignore_index=True,
    )





def run(
    cv_folds: int = 3,
    seed: int = SEED,
    jobs: int = 1,
) -> pd.DataFrame:

    if cv_folds < 2 or jobs < 1:
        raise ValueError(
            "cv_folds must be >= 2 and jobs must be >= 1"
        )

    print("\n========== BASELINE CLASSIFICATION ==========\n")

    data = prepare_classification_data(
        load_data(),
        random_state=seed,
    )

    print(f"Training rows: {len(data.X_train):,}")
    print(f"Holdout rows: {len(data.X_test):,}")
    print(f"Features: {len(data.X_train.columns)}")

    folds = build_cv_folds(data, cv_folds, seed)

    models = build_baseline_models(seed)

    results = []
    all_fold_results = []

    for model_name, model in models.items():

        summary, fold_results = evaluate_baseline(
            model_name=model_name,
            model=model,
            data=data,
            folds=folds,
            jobs=jobs,
        )

        results.append(summary)
        all_fold_results.extend(fold_results)

    comparison = pd.DataFrame(results)

    fold_scores = pd.DataFrame(all_fold_results)

    comparison = comparison.sort_values(
        by=f"cv_{SELECTION_METRIC}_mean",
        ascending=False,
    ).reset_index(drop=True)

    comparison["rank"] = np.arange(1, len(comparison) + 1)

    comparison["best_baseline"] = comparison["rank"].eq(1)

    save_baseline_results(
        comparison,
        fold_scores,
        data,
        folds,
        seed,
        cv_folds,
    )

    print("\n========== BASELINE COMPARISON ==========\n")

    print(
        comparison[
            [
                "rank",
                "model",
                "cv_accuracy_mean",
                "cv_precision_mean",
                "cv_recall_mean",
                "cv_f1_mean",
                "cv_roc_auc_mean",
                "cv_pr_auc_mean",
            ]
        ].to_string(index=False)
    )

    print(f"\nResults saved to: {OUTPUT_DIR}")

    return comparison



def main() -> None:

    parser = argparse.ArgumentParser(
        description="Run baseline City Hotel classification models"
    )

    parser.add_argument("--cv-folds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--jobs", type=int, default=1)

    args = parser.parse_args()

    run(
        cv_folds=args.cv_folds,
        seed=args.seed,
        jobs=args.jobs,
    )


if __name__ == "__main__":
    main()
