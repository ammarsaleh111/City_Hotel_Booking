"""Baseline + tuned hotel cancellation models, evaluated without leakage.

Run from project root:
  python -m src.classification.classification --skip-test
  python -m src.classification.classification --cv-folds 5 --search-iterations 15

Select by training-only group-CV F1. The test set is evaluated only for
final reporting AFTER selection; never tune using test metrics.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, RandomizedSearchCV, cross_validate
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.data.loader import load_data
from src.classification.preprocessing import (
    SEED, build_classification_preprocessor, prepare_classification_data,
)

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "outputs" / "classification"
ARTIFACTS_DIR = ROOT / "artifacts"
SCORING = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
}


def models(seed: int) -> dict:
    return {
        "logistic_regression": LogisticRegression(max_iter=1500, random_state=seed),
        "random_forest": RandomForestClassifier(
            n_estimators=150, min_samples_leaf=2, random_state=seed, n_jobs=1
        ),
        "xgboost": XGBClassifier(
            n_estimators=300, max_depth=5, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9,
            objective="binary:logistic", eval_metric="logloss",
            tree_method="hist", random_state=seed, n_jobs=1,
        ),
    }


def search_spaces() -> dict:
    return {
        "logistic_regression": {
            "model__C": [0.01, 0.1, 1.0, 10.0, 100.0],
            "model__class_weight": [None, "balanced"],
        },
        "random_forest": {
            "model__n_estimators": [150, 250, 400],
            "model__max_depth": [None, 12, 20, 30],
            "model__min_samples_leaf": [1, 2, 4],
            "model__max_features": ["sqrt", 0.7],
            "model__class_weight": [None, "balanced"],
        },
        "xgboost": {
            "model__n_estimators": [200, 350, 500],
            "model__max_depth": [3, 5, 7],
            "model__learning_rate": [0.03, 0.05, 0.1],
            "model__subsample": [0.8, 1.0],
            "model__colsample_bytree": [0.8, 1.0],
            "model__min_child_weight": [1, 5],
            "model__reg_lambda": [1, 5, 10],
        },
    }


def pipeline_for(model) -> Pipeline:
    # The preprocessing is re-fitted INSIDE each CV training fold.
    return Pipeline([
        ("preprocessor", build_classification_preprocessor()),
        ("model", clone(model)),
    ])


def cv_metrics(pipeline, X, y, groups, cv) -> dict:
    results = cross_validate(
        pipeline, X, y, groups=groups, cv=cv, scoring=SCORING,
        error_score="raise", n_jobs=1,
    )
    return {f"cv_{key}": float(results[f"test_{key}"].mean())
            for key in SCORING}


def holdout_metrics(model, X_test, y_test) -> tuple[dict, np.ndarray]:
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
    return metrics, confusion_matrix(y_test, labels, labels=[0, 1])


def run(cv_folds: int = 3, search_iterations: int = 6,
        seed: int = SEED, evaluate_test: bool = True) -> pd.DataFrame:
    if cv_folds < 2 or search_iterations < 1:
        raise ValueError("cv_folds must be >= 2 and search_iterations >= 1")
    data = prepare_classification_data(load_data(), random_state=seed)
    if len(np.unique(data.groups_train)) < cv_folds:
        raise ValueError("Not enough distinct booking profiles for group-CV")
    cv = StratifiedGroupKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Train: {len(data.y_train):,}, test: {len(data.y_test):,}")
    print(f"Cancellation share (train): {data.y_train.mean():.3f}")
    rows, fitted = [], {}
    spaces = search_spaces()
    for name, model in models(seed).items():
        print(f"\n=== {name} ===", flush=True)
        base = pipeline_for(model)
        start = time.perf_counter()
        base_cv = cv_metrics(base, data.X_train, data.y_train,
                             data.groups_train, cv)
        base.fit(data.X_train, data.y_train)
        rows.append({"model": name, "version": "baseline", **base_cv,
                     "seconds": round(time.perf_counter() - start, 2),
                     "best_params": "{}"})
        fitted[(name, "baseline")] = base
        print(f"baseline CV F1: {base_cv['cv_f1']:.4f}", flush=True)

        space = spaces[name]
        combinations = int(np.prod([len(v) for v in space.values()]))
        start = time.perf_counter()
        search = RandomizedSearchCV(
            pipeline_for(model), param_distributions=space,
            n_iter=min(search_iterations, combinations),
            scoring=SCORING, refit="f1", cv=cv, random_state=seed,
            n_jobs=1, error_score="raise",
        )
        search.fit(data.X_train, data.y_train, groups=data.groups_train)
        i = search.best_index_
        tuned_cv = {f"cv_{key}": float(search.cv_results_[f"mean_test_{key}"][i])
                    for key in SCORING}
        rows.append({"model": name, "version": "tuned", **tuned_cv,
                     "seconds": round(time.perf_counter() - start, 2),
                     "best_params": json.dumps(search.best_params_, sort_keys=True)})
        fitted[(name, "tuned")] = search.best_estimator_
        print(f"tuned CV F1: {tuned_cv['cv_f1']:.4f}", flush=True)

    comparison = pd.DataFrame(rows).sort_values("cv_f1", ascending=False).reset_index(drop=True)
    winner = (str(comparison.loc[0, "model"]), str(comparison.loc[0, "version"]))
    print(f"\nWinner by training-only CV F1: {winner}")
    best = fitted[winner]
    joblib.dump(best, ARTIFACTS_DIR / "classification_best_pipeline.joblib")

    if evaluate_test:
        for idx, row in comparison.iterrows():
            metrics, cm = holdout_metrics(
                fitted[(row["model"], row["version"])], data.X_test, data.y_test
            )
            for k, value in metrics.items():
                comparison.loc[idx, k] = value
            if (row["model"], row["version"]) == winner:
                pd.DataFrame(cm, index=["actual_0", "actual_1"],
                             columns=["predicted_0", "predicted_1"]).to_csv(
                                 RESULTS_DIR / "confusion_matrix.csv"
                             )
                print("Winner final test scores:", metrics)

    comparison.to_csv(RESULTS_DIR / "comparison.csv", index=False)
    (RESULTS_DIR / "metadata.json").write_text(json.dumps({
        "selected_model": winner[0], "selected_version": winner[1],
        "selection": "max training-fold group-CV F1 (positive label = canceled)",
        "cv_folds": cv_folds, "search_iterations": search_iterations,
        "seed": seed, "test_evaluated": evaluate_test,
        "prediction_point": "original booking; no post-booking information",
        "classification_threshold": 0.5,
    }, indent=2), encoding="utf-8")
    return comparison


def main() -> None:
    parser = argparse.ArgumentParser(description="City Hotel cancellation classification")
    parser.add_argument("--cv-folds", type=int, default=3)
    parser.add_argument("--search-iterations", type=int, default=6)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--skip-test", action="store_true")
    args = parser.parse_args()
    result = run(args.cv_folds, args.search_iterations, args.seed,
                 evaluate_test=not args.skip_test)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
