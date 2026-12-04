"""Train and compare City Hotel ADR regression models.

Run from the project root:
    python -m src.regression.regression --cv-folds 3 --search-iterations 8

Requires src.regression.preprocessing from the preprocessing phase.
The holdout test set is used only after selection by training-fold CV.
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
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, RandomizedSearchCV, cross_validate
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from src.data.loader import load_data
from src.regression.preprocessing import (
    SEED,
    build_regression_preprocessor,
    prepare_regression_data,
)

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "outputs" / "regression"
ARTIFACTS_DIR = ROOT / "artifacts"


def get_models(seed: int = SEED) -> dict[str, object]:
    """Three different model families: linear, bagged trees, boosted trees."""
    return {
        "ridge": Ridge(alpha=1.0),
        "random_forest": RandomForestRegressor(
            n_estimators=150, min_samples_leaf=2, random_state=seed, n_jobs=1
        ),
        "xgboost": XGBRegressor(
            n_estimators=350, learning_rate=0.05, max_depth=6,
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
            "model__n_estimators": [150, 250, 400],
            "model__max_depth": [None, 12, 20, 30],
            "model__min_samples_leaf": [1, 2, 4],
            "model__max_features": [0.7, 1.0],
        },
        "xgboost": {
            "model__n_estimators": [250, 400, 650],
            "model__max_depth": [3, 5, 7],
            "model__learning_rate": [0.03, 0.05, 0.1],
            "model__subsample": [0.8, 1.0],
            "model__colsample_bytree": [0.8, 1.0],
            "model__min_child_weight": [1, 5],
            "model__reg_lambda": [1, 5, 10],
        },
    }


def build_pipeline(model: object) -> Pipeline:
    """Never preprocess the whole training set before cross-validation."""
    return Pipeline([
        ("preprocessor", build_regression_preprocessor()),
        ("model", clone(model)),
    ])


def make_groups(X: pd.DataFrame) -> np.ndarray:
    """Keep identical predictor profiles out of opposite CV folds."""
    return pd.util.hash_pandas_object(
        X.fillna("<MISSING>"), index=False
    ).to_numpy()


def cv_metrics(estimator, X, y, groups, cv) -> dict:
    scores = cross_validate(
        estimator, X, y, groups=groups, cv=cv,
        scoring={
            "mae": "neg_mean_absolute_error",
            "rmse": "neg_root_mean_squared_error",
            "r2": "r2",
        },
        n_jobs=1, error_score="raise",
    )
    return {
        "cv_mae": float(-scores["test_mae"].mean()),
        "cv_rmse": float(-scores["test_rmse"].mean()),
        "cv_r2": float(scores["test_r2"].mean()),
        "cv_mae_std": float(scores["test_mae"].std()),
    }


def test_metrics(pipeline: Pipeline, X_test, y_test) -> dict:
    predictions = pipeline.predict(X_test)
    return {
        "test_mae": float(mean_absolute_error(y_test, predictions)),
        "test_rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "test_r2": float(r2_score(y_test, predictions)),
    }


def run(*, cv_folds: int = 3, search_iterations: int = 8,
        seed: int = SEED, evaluate_test: bool = True) -> pd.DataFrame:
    """Run 3 baselines + 3 tuned experiments; select by CV MAE only.

    The test set is scored once for reporting AFTER CV-based selection.
    Never adjust feature rules or search spaces based on test scores.
    """
    if cv_folds < 2 or search_iterations < 1:
        raise ValueError("cv_folds must be >= 2 and search_iterations >= 1")

    data = prepare_regression_data(load_data(), random_state=seed)
    groups = make_groups(data.X_train)
    if np.unique(groups).size < cv_folds:
        raise ValueError("Not enough unique groups for requested CV folds")
    cv = GroupKFold(n_splits=cv_folds)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Rows: train={len(data.y_train):,}, test={len(data.y_test):,}")
    print(f"Row exclusions: {data.exclusions}")
    print("Selection criterion: lowest group-CV MAE (test untouched).")

    rows, fitted = [], {}
    spaces = get_search_spaces()
    for name, model in get_models(seed).items():
        print(f"\n=== {name} ===", flush=True)
        baseline = build_pipeline(model)
        start = time.perf_counter()
        baseline_scores = cv_metrics(baseline, data.X_train, data.y_train, groups, cv)
        baseline.fit(data.X_train, data.y_train)
        rows.append({
            "model": name, "version": "baseline", **baseline_scores,
            "training_seconds": round(time.perf_counter() - start, 2),
            "parameters": json.dumps({}),
        })
        fitted[(name, "baseline")] = baseline
        print(f"baseline CV MAE={baseline_scores['cv_mae']:.3f}", flush=True)

        start = time.perf_counter()
        search = RandomizedSearchCV(
            estimator=build_pipeline(model),
            param_distributions=spaces[name],
            n_iter=min(search_iterations, int(np.prod([len(v) for v in spaces[name].values()]))),
            scoring={
                "mae": "neg_mean_absolute_error",
                "rmse": "neg_root_mean_squared_error",
                "r2": "r2",
            },
            refit="mae", cv=cv,
            random_state=seed, n_jobs=1,
            error_score="raise", verbose=0,
        )
        search.fit(data.X_train, data.y_train, groups=groups)
        winner_index = search.best_index_
        tuned_scores = {
            "cv_mae": float(-search.cv_results_["mean_test_mae"][winner_index]),
            "cv_rmse": float(-search.cv_results_["mean_test_rmse"][winner_index]),
            "cv_r2": float(search.cv_results_["mean_test_r2"][winner_index]),
            "cv_mae_std": float(search.cv_results_["std_test_mae"][winner_index]),
        }
        rows.append({
            "model": name, "version": "tuned", **tuned_scores,
            "training_seconds": round(time.perf_counter() - start, 2),
            "parameters": json.dumps(search.best_params_, sort_keys=True),
        })
        fitted[(name, "tuned")] = search.best_estimator_
        print(f"tuned CV MAE={-search.best_score_:.3f} | params={search.best_params_}", flush=True)

    results = pd.DataFrame(rows).sort_values("cv_mae").reset_index(drop=True)
    selected = results.iloc[0]
    best_key = (str(selected["model"]), str(selected["version"]))
    best_pipeline = fitted[best_key]
    print(f"\nSelected (CV): {best_key} | CV MAE={selected['cv_mae']:.3f}")

    # Save the whole fitted preprocessing + model pipeline for inference.
    joblib.dump(best_pipeline, ARTIFACTS_DIR / "adr_best_pipeline.joblib")
    if evaluate_test:
        # Test all models exactly once for the required academic comparison,
        # but NEVER reselect the winner using test results.
        for i, row in results.iterrows():
            result = test_metrics(fitted[(row["model"], row["version"])],
                                  data.X_test, data.y_test)
            for metric, value in result.items():
                results.loc[i, metric] = value
        selected_test = test_metrics(best_pipeline, data.X_test, data.y_test)
        print("Final selected-model test metrics:", selected_test)

    results.to_csv(RESULTS_DIR / "comparison.csv", index=False)
    metadata = {
        "selected_model": best_key[0], "selected_version": best_key[1],
        "selection_metric": "group-CV MAE (smaller is better)",
        "cv_folds": cv_folds, "search_iterations": search_iterations,
        "random_seed": seed, "data_exclusions": data.exclusions,
        "feature_count_before_encoding": int(data.X_train.shape[1]),
        "test_evaluated": evaluate_test,
    }
    (RESULTS_DIR / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(f"Saved comparison: {RESULTS_DIR / 'comparison.csv'}")
    print(f"Saved fitted pipeline: {ARTIFACTS_DIR / 'adr_best_pipeline.joblib'}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="ADR regression comparison")
    parser.add_argument("--cv-folds", type=int, default=3)
    parser.add_argument("--search-iterations", type=int, default=8)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--skip-test", action="store_true",
                        help="Explore CV without opening the final holdout test set")
    args = parser.parse_args()
    results = run(cv_folds=args.cv_folds,
                  search_iterations=args.search_iterations,
                  seed=args.seed, evaluate_test=not args.skip_test)
    print("\n", results.to_string(index=False))


if __name__ == "__main__":
    main()
