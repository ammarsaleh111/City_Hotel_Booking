"""Model settings and training-fold search for booking cancellations."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

from src.classification.preprocessing import (
    ClassificationData,
    build_classification_pipeline,
)
from src.data.loader import load_data
from src.tuning.shared import (
    add_tuning_arguments, compare_pipelines, finish_experiment, validate_tuning_options,
)
from src.classification.preprocessing import SEED, prepare_classification_data

ROOT = Path(__file__).resolve().parents[3]
RESULTS_DIR = ROOT / "outputs" / "classification"
ARTIFACT = ROOT / "artifacts" / "classification_best_pipeline.joblib"


SCORING = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
}

# this is what i have tried 

# def models(seed: int) -> dict:
#     return {
#         "logistic_regression": LogisticRegression(max_iter=1500, random_state=seed),
#         "random_forest": RandomForestClassifier(
#             n_estimators=150, min_samples_leaf=2, random_state=seed, n_jobs=1
#         ),
#         "xgboost": XGBClassifier(
#             n_estimators=300, max_depth=5, learning_rate=0.05,
#             subsample=0.9, colsample_bytree=0.9,
#             objective="binary:logistic", eval_metric="logloss",
#             tree_method="hist", random_state=seed, n_jobs=1,
#         ),
#         "catboost": CatBoostClassifier(
#             iterations=300,
#             depth=6,
#             learning_rate=0.05,
#             l2_leaf_reg=3,
#             random_strength=1.0,
#             loss_function="Logloss",
#             verbose=False,
#             random_seed=seed,
#             thread_count=1,
#             allow_writing_files=False,
#         ),
#     }


# def search_spaces() -> dict:
#     return {
#         "logistic_regression": {
#             "model__C": [0.01, 0.1, 1.0, 10.0, 100.0],
#             "model__class_weight": [None, "balanced"],
#         },
#         "random_forest": {
#             "model__n_estimators": [150, 250, 400],
#             "model__max_depth": [None, 12, 20, 30],
#             "model__min_samples_leaf": [1, 2, 4],
#             "model__max_features": ["sqrt", 0.7],
#             "model__class_weight": [None, "balanced"],
#         },
#         "xgboost": {
#             "model__n_estimators": [200, 350, 500],
#             "model__max_depth": [3, 5, 7],
#             "model__learning_rate": [0.03, 0.05, 0.1],
#             "model__subsample": [0.8, 1.0],
#             "model__colsample_bytree": [0.8, 1.0],
#             "model__min_child_weight": [1, 5],
#             "model__reg_lambda": [1, 5, 10],
#         },
#         "catboost": {
#             "model__iterations": [200, 300, 500, 700],
#             "model__depth": [4, 5, 6, 7, 8],
#             "model__learning_rate": [0.03, 0.05, 0.1],
#             "model__l2_leaf_reg": [3, 5, 7, 9],
#             "model__random_strength": [0.0, 0.5, 1.0],
#         },
#     }

# what is the best combination 



def models(seed: int) -> dict:
    return {
        "logistic_regression": LogisticRegression(
            max_iter=1500,
            random_state=seed,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=90, max_depth=16, min_samples_leaf=1,
            max_features=0.45, class_weight="balanced",
            random_state=seed, n_jobs=1,
        ),
        "xgboost": XGBClassifier(
            n_estimators=220, max_depth=9, learning_rate=0.12,
            min_child_weight=3, reg_lambda=2,
            subsample=0.9, colsample_bytree=0.9,
            objective="binary:logistic", eval_metric="logloss",
            tree_method="hist", random_state=seed, n_jobs=1,
        ),
        "catboost": CatBoostClassifier(
            iterations=500,
            depth=6,
            learning_rate=0.1,
            l2_leaf_reg=9,
            random_strength=1.0,
            loss_function="Logloss",
            verbose=False,
            random_seed=seed,
            thread_count=1,
            allow_writing_files=False,
        ),
    }


def search_spaces() -> dict[str, dict[str, list]]:
    return {
         "logistic_regression": {
            "model__C": [0.01, 0.1, 1.0, 10.0, 100.0],
            "model__class_weight": [None, "balanced"],
        },
        "random_forest": {
            "model__n_estimators": [90, 150, 250, 400],
            "model__max_depth": [None, 12, 16, 20, 30],
            "model__min_samples_leaf": [1, 2, 4],
            "model__max_features": [0.45, 0.7, "sqrt"],
            "model__class_weight": [None, "balanced"],
        },
        "xgboost": {
            "model__n_estimators": [200, 220, 300, 350, 500],
            "model__max_depth": [3, 5, 7, 9],
            "model__learning_rate": [0.03, 0.05, 0.1, 0.12],
            "model__subsample": [0.8, 0.9, 1.0],
            "model__colsample_bytree": [0.8, 0.9, 1.0],
            "model__min_child_weight": [1, 3, 5],
            "model__reg_lambda": [1, 2, 5, 10],
        },
        "catboost": {
            "model__iterations": [200, 300, 500, 700],
            "model__depth": [4, 5, 6, 7, 8],
            "model__learning_rate": [0.03, 0.05, 0.1],
            "model__l2_leaf_reg": [3, 5, 7, 9],
            "model__random_strength": [0.0, 0.5, 1.0],
        },
    }


def pipeline_for(model, feature_view: str = "baseline") -> Pipeline:
    return build_classification_pipeline(model, feature_view)


def classification_cv_folds(data: ClassificationData, cv_folds: int, seed: int):
    if np.unique(data.groups_train).size < cv_folds:
        raise ValueError("Not enough distinct booking profiles for the requested classification folds")
    cv = StratifiedGroupKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    folds = list(cv.split(data.X_train, data.y_train, data.groups_train))
    for train, validation in folds:
        if data.y_train.iloc[train].nunique() != 2 or data.y_train.iloc[validation].nunique() != 2:
            raise ValueError("Each classification CV fold needs both classes. Change the fold count.")
    return folds


def tune_classification(data: ClassificationData, cv_folds: int, search_iterations: int,
                        seed: int, jobs: int):
    folds = classification_cv_folds(data, cv_folds, seed)

    pipelines = {}

    feature_views = {
        "logistic_regression": "log",
        "random_forest": "enhanced",
    }
    for name, model in models(seed).items():
        pipelines[name] = pipeline_for(model, feature_views.get(name, "baseline"))

    report = compare_pipelines(
        pipelines, search_spaces(), {"logistic_regression"}, data.X_train, data.y_train,
        folds, SCORING, "f1", search_iterations=search_iterations, seed=seed, jobs=jobs,
    )
    return report, folds


def holdout_metrics(model, X_test, y_test) -> dict:
    labels = model.predict(X_test)
    scores = model.predict_proba(X_test)[:, 1]
    metrics = {
        "test_accuracy": float(accuracy_score(y_test, labels)),
        "test_precision": float(precision_score(y_test, labels, zero_division=0)),
        "test_recall": float(recall_score(y_test, labels, zero_division=0)),
        "test_f1": float(f1_score(y_test, labels, zero_division=0)),
        "test_roc_auc": float(roc_auc_score(y_test, scores)),
        "test_pr_auc": float(average_precision_score(y_test, scores)),
    }
    tn, fp, fn, tp = confusion_matrix(y_test, labels, labels=[0, 1]).ravel()
    return {**metrics, "test_tn": int(tn), "test_fp": int(fp),
            "test_fn": int(fn), "test_tp": int(tp)}


def run(cv_folds: int = 3, search_iterations: int = 12,
        seed: int = SEED, evaluate_test: bool = False, jobs: int = 1) -> pd.DataFrame:
    """Tune cancellation classifiers and optionally evaluate the untouched holdout."""
    validate_tuning_options(cv_folds, search_iterations, jobs)
    data = prepare_classification_data(load_data(), random_state=seed)
    print(f"Rows: train={len(data.X_train):,}, holdout={len(data.X_test):,}", flush=True)
    report, _ = tune_classification(data, cv_folds, search_iterations, seed, jobs)
    comparison = finish_experiment(
        report, data, holdout_metrics=holdout_metrics,
        evaluate_test=evaluate_test, output_dir=RESULTS_DIR, artifact=ARTIFACT,
    )
    if evaluate_test:
        winner = comparison.iloc[0]
        pd.DataFrame([
            [int(winner["test_tn"]), int(winner["test_fp"])],
            [int(winner["test_fn"]), int(winner["test_tp"])],
        ], index=["actual_0", "actual_1"], columns=["predicted_0", "predicted_1"]).to_csv(
            RESULTS_DIR / "confusion_matrix.csv"
        )
    return comparison


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune City Hotel cancellation classifiers")
    add_tuning_arguments(parser, SEED)
    args = parser.parse_args()
    result = run(
        cv_folds=args.cv_folds, search_iterations=args.search_iterations, seed=args.seed,
        evaluate_test=args.evaluate_test, jobs=args.jobs,
    )
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
