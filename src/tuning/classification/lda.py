"""LDA dimensionality-reduction experiment for IsCanceled classification.

Run from project root:
    python -m src.tuning.classification.lda
    python -m src.tuning.classification.lda --pca-dir outputs/classification/pca/tuning --evaluate-test
"""
from __future__ import annotations

import argparse
import json
import time
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.classification.preprocessing import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    SEED,
    ClassificationData,
    prepare_classification_data,
)
from src.data.loader import load_data
from src.tuning.classification.search import SCORING, holdout_metrics
from src.tuning.shared import summarize_cv

ROOT = Path(__file__).resolve().parents[3]
RESULTS_DIR = ROOT / "outputs" / "classification" / "lda"
PCA_DEFAULT_DIR = ROOT / "outputs" / "classification" / "pca" / "tuning"
ARTIFACT = ROOT / "artifacts" / "classification_lda_best_pipeline.joblib"

LR_GRID = {
    "model__C": [0.01, 0.1, 1.0, 10.0, 100.0],
    "model__class_weight": [None, "balanced"],
}


def build_dense_classification_preprocessor() -> ColumnTransformer:
    """Dense CV-safe preprocessor matching the Original and PCA experiments."""
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore", min_frequency=0.005, sparse_output=False
        )),
    ])
    return ColumnTransformer(
        [
            ("numeric", numeric, NUMERIC_FEATURES),
            ("categorical", categorical, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        sparse_threshold=0,
    )


def build_lda_pipeline(seed: int = SEED) -> Pipeline:
    """Preprocessing -> 1-component SVD LDA -> LogisticRegression.

    Inside GridSearchCV, Pipeline passes each training fold's y to LDA.fit_transform
    and never touches validation fold labels.
    """
    return Pipeline([
        ("preprocessor", build_dense_classification_preprocessor()),
        ("lda", LinearDiscriminantAnalysis(n_components=1, solver="svd")),
        ("model", LogisticRegression(max_iter=1500, random_state=seed)),
    ])


def build_cv_folds(
    data: ClassificationData, cv_folds: int, seed: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Reproduce the exact stratified grouped CV folds used in search.py and PCA."""
    if np.unique(data.groups_train).size < cv_folds:
        raise ValueError("Not enough distinct booking profiles for the requested folds")
    cv = StratifiedGroupKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    folds = list(cv.split(data.X_train, data.y_train, data.groups_train))
    for train_idx, val_idx in folds:
        if (
            data.y_train.iloc[train_idx].nunique() != 2
            or data.y_train.iloc[val_idx].nunique() != 2
        ):
            raise ValueError("Each CV fold must contain both classes.")
    return folds


def build_split_assignments(
    X_train: pd.DataFrame, X_test: pd.DataFrame, folds: list[tuple[np.ndarray, np.ndarray]]
) -> pd.DataFrame:
    """Match shared.py's split_assignments.csv layout exactly."""
    cv_fold = np.zeros(len(X_train), dtype=int)
    for fold_num, (_, val_idx) in enumerate(folds, start=1):
        cv_fold[val_idx] = fold_num
    assignments = pd.concat(
        [
            pd.DataFrame({
                "prepared_row": X_train.index,
                "split": "train",
                "validation_fold": pd.Series(cv_fold, dtype="Int64"),
            }),
            pd.DataFrame({
                "prepared_row": X_test.index,
                "split": "holdout",
                "validation_fold": pd.Series([pd.NA] * len(X_test), dtype="Int64"),
            }),
        ],
        ignore_index=True,
    )
    return assignments.sort_values("prepared_row").reset_index(drop=True)


def verify_fold_assignments(
    pca_dir: Path, current_assignments: pd.DataFrame
) -> None:
    """Ensure saved PCA results used the exact same train/holdout split and CV folds."""
    pca_splits_path = pca_dir / "split_assignments.csv"
    if not pca_splits_path.exists():
        raise FileNotFoundError(
            f"Cannot verify PCA folds: missing {pca_splits_path}"
        )
    saved = pd.read_csv(pca_splits_path)
    expected_cols = ["prepared_row", "split", "validation_fold"]
    if list(saved.columns) != expected_cols:
        raise ValueError(
            f"Unexpected columns in {pca_splits_path}: {list(saved.columns)}"
        )
    saved = saved.sort_values("prepared_row").reset_index(drop=True)
    saved["validation_fold"] = saved["validation_fold"].astype("Int64")
    saved["prepared_row"] = saved["prepared_row"].astype(current_assignments["prepared_row"].dtype)

    if not saved.equals(current_assignments):
        raise ValueError(
            f"Fold assignments in {pca_splits_path} do not match the current "
            "train/holdout split or CV folds. Re-run PCA with matching seed/cv-folds."
        )


def load_verified_pca_rows(
    pca_dir: Path, current_assignments: pd.DataFrame
) -> pd.DataFrame:
    """Verify fold parity, then load the Original and PCA rows from the PCA comparison."""
    verify_fold_assignments(pca_dir, current_assignments)
    comparison_path = pca_dir / "comparison.csv"
    if not comparison_path.exists():
        raise FileNotFoundError(f"Missing PCA comparison file: {comparison_path}")
    df = pd.read_csv(comparison_path)

    # Normalize variant column name if the PCA script used "model" or "representation".
    if "variant" not in df.columns:
        for alt in ("representation", "model", "name"):
            if alt in df.columns:
                df = df.rename(columns={alt: "variant"})
                break
    if "variant" not in df.columns:
        raise ValueError(f"No variant/model column found in {comparison_path}")

    canonical = {
        "original": "Original",
        "original_features": "Original",
        "logistic_regression": "Original",
        "pca": "PCA",
        "pca_logistic_regression": "PCA",
    }
    df["variant"] = df["variant"].astype(str).map(
        lambda v: canonical.get(v.strip().lower(), v.strip())
    )
    rows = df.loc[df["variant"].isin(["Original", "PCA"])].copy()
    if set(rows["variant"]) != {"Original", "PCA"} or len(rows) != 2:
        raise ValueError(
            f"Expected exactly one Original and one PCA row in {comparison_path}; "
            f"found {rows['variant'].tolist()}"
        )
    return rows.reset_index(drop=True)


def run_lda_search(
    data: ClassificationData,
    folds: list[tuple[np.ndarray, np.ndarray]],
    *,
    seed: int,
    jobs: int,
) -> tuple[dict, pd.DataFrame, Pipeline]:
    """Grid-search LogisticRegression on top of fold-fitted 1D LDA."""
    base_pipeline = build_lda_pipeline(seed)
    search = GridSearchCV(
        base_pipeline,
        LR_GRID,
        scoring=SCORING,
        cv=folds,
        refit=False,
        n_jobs=jobs,
        error_score="raise",
        pre_dispatch="n_jobs",
    )
    start = time.perf_counter()
    search.fit(data.X_train, data.y_train)
    wall_seconds = time.perf_counter() - start

    results = search.cv_results_
    f1_scores = np.asarray(results["mean_test_f1"], dtype=float)
    if not np.isfinite(f1_scores).any():
        raise ValueError("LDA grid search produced no finite CV F1 scores.")
    best_idx = int(np.argmax(np.where(np.isfinite(f1_scores), f1_scores, -np.inf)))

    trials = []
    best_row = None
    for idx, params in enumerate(results["params"]):
        summary = summarize_cv(
            {
                metric: [
                    results[f"split{fold}_test_{metric}"][idx]
                    for fold in range(len(folds))
                ]
                for metric in SCORING
            },
            SCORING,
        )
        trial = {
            "variant": "LDA",
            "candidate": idx + 1,
            "strategy": "grid",
            "selected_for_model": idx == best_idx,
            "representation_dim": 1,
            **summary,
            "mean_fold_fit_seconds": float(results["mean_fit_time"][idx]),
            "mean_fold_score_seconds": float(results["mean_score_time"][idx]),
            "parameters": json.dumps(params, sort_keys=True),
        }
        trials.append(trial)
        if idx == best_idx:
            best_row = {
                "variant": "LDA",
                "representation_dim": 1,
                **summary,
                "mean_fold_fit_seconds": trial["mean_fold_fit_seconds"],
                "cv_wall_seconds": float(wall_seconds),
                "parameters": trial["parameters"],
            }

    best_pipeline = build_lda_pipeline(seed).set_params(**results["params"][best_idx])
    return best_row, pd.DataFrame(trials), best_pipeline


def build_variant_pipeline(
    variant: str, params_json: str, *, seed: int, pca_components: int | float | None = None
) -> Pipeline:
    """Reconstruct the complete inference pipeline for the winning variant."""
    params = json.loads(params_json)
    if variant == "LDA":
        return build_lda_pipeline(seed).set_params(**params)
    if variant == "Original":
        return Pipeline([
            ("preprocessor", build_dense_classification_preprocessor()),
            ("model", LogisticRegression(max_iter=1500, random_state=seed)),
        ]).set_params(**params)
    if variant == "PCA":
        from sklearn.decomposition import PCA
        n_comp = params.pop("pca__n_components", pca_components)
        return Pipeline([
            ("preprocessor", build_dense_classification_preprocessor()),
            ("pca", PCA(n_components=n_comp, random_state=seed)),
            ("model", LogisticRegression(max_iter=1500, random_state=seed)),
        ]).set_params(**params)
    raise ValueError(f"Unknown variant: {variant}")


def run(
    *,
    cv_folds: int = 3,
    seed: int = SEED,
    jobs: int = 1,
    pca_dir: Path = PCA_DEFAULT_DIR,
    evaluate_test: bool = False,
    output_dir: Path = RESULTS_DIR,
    artifact_path: Path = ARTIFACT,
    data: ClassificationData | None = None,
) -> pd.DataFrame:
    if cv_folds < 2 or jobs < 1:
        raise ValueError("cv_folds must be >= 2 and jobs must be >= 1")

    if data is None:
        data = prepare_classification_data(load_data(), random_state=seed)
    folds = build_cv_folds(data, cv_folds, seed)
    assignments = build_split_assignments(data.X_train, data.X_test, folds)

    pca_rows = load_verified_pca_rows(Path(pca_dir), assignments)
    lda_row, lda_trials, lda_pipeline = run_lda_search(
        data, folds, seed=seed, jobs=jobs
    )

    comparison = pd.concat(
        [pca_rows, pd.DataFrame([lda_row])], ignore_index=True, sort=False
    )
    comparison = comparison.sort_values("cv_f1", ascending=False, kind="stable").reset_index(drop=True)

    winner_row = comparison.iloc[0]
    winner_variant = str(winner_row["variant"])
    print(f"Selected by mean CV F1: {winner_variant} (F1={winner_row['cv_f1']:.4f})", flush=True)

    target_dir = Path(output_dir) if evaluate_test else Path(output_dir) / "tuning"
    target_dir.mkdir(parents=True, exist_ok=True)

    if evaluate_test:
        if winner_variant == "LDA":
            winner_pipeline = lda_pipeline
        else:
            pca_dim = (
                int(winner_row["representation_dim"])
                if "representation_dim" in winner_row and pd.notna(winner_row["representation_dim"])
                else None
            )
            winner_pipeline = build_variant_pipeline(
                winner_variant,
                str(winner_row["parameters"]),
                seed=seed,
                pca_components=pca_dim,
            )
        t0 = time.perf_counter()
        winner_pipeline.fit(data.X_train, data.y_train)
        fit_secs = time.perf_counter() - t0
        test_scores = holdout_metrics(winner_pipeline, data.X_test, data.y_test)
        comparison.loc[0, "final_fit_seconds"] = fit_secs
        for k, v in test_scores.items():
            comparison.loc[0, k] = v

        artifact_path = Path(artifact_path)
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(winner_pipeline, artifact_path)
        print(f"Saved winning pipeline ({winner_variant}) to {artifact_path}", flush=True)

    comparison.to_csv(target_dir / "comparison.csv", index=False)
    lda_trials.to_csv(target_dir / "lda_search_trials.csv", index=False)
    assignments.to_csv(target_dir / "split_assignments.csv", index=False)
    (target_dir / "metadata.json").write_text(
        json.dumps(
            {
                "task": "classification_lda_comparison",
                "selection_metric": "maximum stratified grouped CV F1 (canceled=1)",
                "classification_threshold": 0.5,
                "cv_folds": cv_folds,
                "random_seed": seed,
                "grid": LR_GRID,
                "reused_pca_dir": str(pca_dir),
                "selected_variant": winner_variant,
                "test_evaluated": evaluate_test,
                "artifact_path": str(artifact_path) if evaluate_test else None,
                "train_rows": len(data.X_train),
                "holdout_rows": len(data.X_test),
                "features": list(data.X_train.columns),
                "versions": {
                    pkg: version(pkg) for pkg in ("pandas", "numpy", "scikit-learn")
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Reports saved to {target_dir}", flush=True)
    return comparison


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare Original, PCA, and 1-component LDA for IsCanceled"
    )
    parser.add_argument("--cv-folds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument(
        "--pca-dir",
        type=Path,
        default=PCA_DEFAULT_DIR,
        help="Directory containing saved PCA comparison.csv and split_assignments.csv",
    )
    holdout = parser.add_mutually_exclusive_group()
    holdout.add_argument(
        "--evaluate-test",
        action="store_true",
        help="Fit the CV winner on full train, score holdout, and save pipeline.",
    )
    holdout.add_argument(
        "--skip-test",
        action="store_false",
        dest="evaluate_test",
        help="Run CV comparison only without scoring holdout (default).",
    )
    parser.set_defaults(evaluate_test=False)
    args = parser.parse_args()
    result = run(
        cv_folds=args.cv_folds,
        seed=args.seed,
        jobs=args.jobs,
        pca_dir=args.pca_dir,
        evaluate_test=args.evaluate_test,
    )
    print("\n" + result.to_string(index=False))


if __name__ == "__main__":
    main()