"""Model settings and training-fold search for Average Daily Rate."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from src.regression.preprocessing import SEED, RegressionData, build_regression_preprocessor
from src.data.loader import load_data
from src.tuning.shared import (
    add_tuning_arguments, compare_pipelines, finish_experiment, validate_tuning_options,
)
from src.regression.preprocessing import prepare_regression_data

ROOT = Path(__file__).resolve().parents[3]
RESULTS_DIR = ROOT / "outputs" / "regression"
ARTIFACT = ROOT / "artifacts" / "adr_best_pipeline.joblib"

SCORING = {
    "mae": "neg_mean_absolute_error",
    "rmse": "neg_root_mean_squared_error",
    "r2": "r2",
}


def get_models(seed: int = SEED) -> dict[str, object]:
    """Three different model families: linear, bagged trees, boosted trees."""
    return {
        # Previous baseline: alpha=1.0.
        "ridge": Ridge(alpha=10.0),
        "random_forest": RandomForestRegressor(
            # Previous baseline: n_estimators=150, max_depth=None,
            # min_samples_leaf=2, max_features=1.0.
            n_estimators=90, max_depth=None, min_samples_leaf=4,
            max_features=0.45, random_state=seed, n_jobs=1,
        ),
        "xgboost": XGBRegressor(
            # Previous baseline: n_estimators=350, max_depth=6, learning_rate=0.05.
            n_estimators=220, learning_rate=0.12, max_depth=9,
            min_child_weight=3, reg_lambda=2,
            subsample=0.9, colsample_bytree=0.9,
            objective="reg:squarederror", tree_method="hist",
            random_state=seed, n_jobs=1,
        ),
    }


def get_search_spaces() -> dict[str, dict[str, list]]:
    """Search model settings; preprocessing is refitted inside every CV fold."""
    return {
        "ridge": {
            "model__alpha": [0.01, 0.1, 1.0, 10.0, 100.0],
        },
        "random_forest": {
            "model__n_estimators": [90, 150, 250, 400],
            "model__max_depth": [None, 12, 20, 30],
            "model__min_samples_leaf": [1, 2, 4],
            "model__max_features": [0.45, 0.7, 1.0],
        },
        "xgboost": {
            "model__n_estimators": [220, 250, 400, 650],
            "model__max_depth": [3, 5, 7, 9],
            "model__learning_rate": [0.03, 0.05, 0.1, 0.12],
            "model__subsample": [0.8, 0.9, 1.0],
            "model__colsample_bytree": [0.8, 0.9, 1.0],
            "model__min_child_weight": [1, 3, 5],
            "model__reg_lambda": [1, 2, 5, 10],
        },
    }


def build_pipeline(model: object) -> Pipeline:
    """Never preprocess the whole training set before cross-validation."""
    return Pipeline([
        ("preprocessor", build_regression_preprocessor()),
        ("model", model),
    ])


def make_groups(X: pd.DataFrame) -> np.ndarray:
    """Keep identical predictor profiles out of opposite CV folds."""
    return pd.util.hash_pandas_object(
        X.fillna("<MISSING>"), index=False
    ).to_numpy()


def regression_cv_folds(data: RegressionData, cv_folds: int):
    groups = make_groups(data.X_train)
    if np.unique(groups).size < cv_folds:
        raise ValueError("Not enough unique booking profiles for the requested regression folds")
    folds = list(GroupKFold(n_splits=cv_folds).split(data.X_train, data.y_train, groups))
    return folds


def tune_regression(data: RegressionData, cv_folds: int, search_iterations: int,
                    seed: int, jobs: int):
    folds = regression_cv_folds(data, cv_folds)
    pipelines = {name: build_pipeline(model) for name, model in get_models(seed).items()}
    report = compare_pipelines(
        pipelines, get_search_spaces(), {"ridge"}, data.X_train, data.y_train,
        folds, SCORING, "mae", search_iterations=search_iterations, seed=seed, jobs=jobs,
    )
    return report, folds


def test_metrics(pipeline: Pipeline, X_test, y_test) -> dict:
    predictions = pipeline.predict(X_test)
    return {
        "test_mae": float(mean_absolute_error(y_test, predictions)),
        "test_rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "test_r2": float(r2_score(y_test, predictions)),
    }


def run(*, cv_folds: int = 3, search_iterations: int = 12,
        seed: int = SEED, evaluate_test: bool = False, jobs: int = 1) -> pd.DataFrame:
    """Tune ADR regressors and optionally evaluate the untouched holdout."""
    validate_tuning_options(cv_folds, search_iterations, jobs)
    data = prepare_regression_data(load_data(), random_state=seed)
    print(f"Rows: train={len(data.X_train):,}, holdout={len(data.X_test):,}", flush=True)
    report, _ = tune_regression(data, cv_folds, search_iterations, seed, jobs)
    return finish_experiment(
        report, data, holdout_metrics=test_metrics,
        evaluate_test=evaluate_test, output_dir=RESULTS_DIR, artifact=ARTIFACT,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune City Hotel ADR regressors")
    add_tuning_arguments(parser, SEED)
    args = parser.parse_args()
    result = run(
        cv_folds=args.cv_folds, search_iterations=args.search_iterations, seed=args.seed,
        evaluate_test=args.evaluate_test, jobs=args.jobs,
    )
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
