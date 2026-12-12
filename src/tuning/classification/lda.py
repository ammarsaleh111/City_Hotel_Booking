"""LDA dimensionality-reduction experiment for IsCanceled classification.

Run from project root:
    python -m src.tuning.classification.lda
    python -m src.tuning.classification.lda --accuracy --jobs 4
    python -m src.tuning.classification.lda --pca-dir outputs/pca/classification
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import GridSearchCV, cross_validate
from sklearn.pipeline import Pipeline

from src.classification.preprocessing import (
    SEED,
    ClassificationData,
    prepare_classification_data,
)
from src.data.loader import load_data
from src.tuning.classification.search import classification_cv_folds as build_cv_folds, holdout_metrics
from src.tuning.pca_experiment import (
    LOGISTIC_GRID as LR_GRID,
    OUTPUT_DIR as PCA_OUTPUT_DIR,
    PCA_THRESHOLDS,
    build_original_classifier,
    build_pca_pipeline,
    classification_pca_scoring,
    run_classification_pca,
)
from src.tuning.shared import SearchReport, build_split_assignments, summarize_cv, write_report

ROOT = Path(__file__).resolve().parents[3]
RESULTS_DIR = ROOT / "outputs" / "classification" / "lda"
PCA_DEFAULT_DIR = PCA_OUTPUT_DIR / "classification"
ARTIFACT = ROOT / "artifacts" / "classification_lda_best_pipeline.joblib"

def build_dense_classification_preprocessor() -> ColumnTransformer:
    """Reuse the exact encoding used by the Original and PCA experiments."""
    return build_original_classifier().named_steps["preprocessor"]


def build_lda_pipeline(seed: int = SEED) -> Pipeline:
    """Learn the one-dimensional LDA projection inside each training fold."""
    original = build_original_classifier(seed)
    return Pipeline([
        ("preprocessor", original.named_steps["preprocessor"]),
        ("lda", LinearDiscriminantAnalysis(n_components=1, solver="svd")),
        ("model", original.named_steps["model"]),
    ])


def verify_fold_assignments(
    pca_dir: Path, current_assignments: pd.DataFrame
) -> None:
    """Ensure saved PCA results used the exact same train/holdout split and CV folds."""
    pca_splits_path = pca_dir / "split_assignments.csv"
    if not pca_splits_path.exists():
        raise FileNotFoundError(
            f"Cannot verify PCA folds: missing {pca_splits_path}"
        )
    saved = pd.read_csv(pca_splits_path, dtype={"validation_fold": "Int64"})
    expected_cols = ["prepared_row", "split", "validation_fold"]
    if list(saved.columns) != expected_cols:
        raise ValueError(
            f"Unexpected columns in {pca_splits_path}: {list(saved.columns)}"
        )
    saved = saved.sort_values("prepared_row").reset_index(drop=True)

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
                df["variant"] = df[alt]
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
    if "output_features" not in rows:
        rows["output_features"] = rows["representation_dim"]
    if "representation_dim" not in rows:
        rows["representation_dim"] = rows["output_features"]
    rows["representation"] = rows["variant"].str.lower()
    if not np.isfinite(rows["cv_f1"]).all():
        raise ValueError(f"Original and PCA rows must have finite CV F1 scores in {comparison_path}")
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
    scoring = classification_pca_scoring()
    search = GridSearchCV(
        base_pipeline,
        LR_GRID,
        scoring=scoring,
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
                for metric in scoring
            },
            scoring,
        )
        trial = {
            "task": "classification",
            "model": "logistic_regression",
            "representation": "lda",
            "variant": "LDA",
            "candidate": idx + 1,
            "strategy": "grid",
            "selected_for_representation": idx == best_idx,
            "representation_dim": 1,
            "output_features": 1,
            **summary,
            "mean_fold_fit_seconds": float(results["mean_fit_time"][idx]),
            "std_fold_fit_seconds": float(results["std_fit_time"][idx]),
            "mean_fold_score_seconds": float(results["mean_score_time"][idx]),
            "parameters": json.dumps(params, sort_keys=True),
        }
        trials.append(trial)
        if idx == best_idx:
            best_row = {**trial, "search_seconds": wall_seconds}

    best_pipeline = build_lda_pipeline(seed).set_params(**results["params"][best_idx])
    return best_row, pd.DataFrame(trials), best_pipeline


def build_variant_pipeline(
    variant: str, params_json: str, *, seed: int, pca_components: int | float | None = None
) -> Pipeline:
    """Reconstruct the complete inference pipeline for the winning variant."""
    params = json.loads(params_json)
    if variant == "LDA":
        return build_lda_pipeline(seed).set_params(**params)
    original = build_original_classifier(seed)
    if variant == "Original":
        return original.set_params(**params)
    if variant == "PCA":
        if "reduce__n_components" not in params:
            params["reduce__n_components"] = params.pop("pca__n_components", pca_components)
        return build_pca_pipeline(original).set_params(**params)
    raise ValueError(f"Unknown variant: {variant}")


def run(
    *,
    cv_folds: int = 3,
    seed: int = SEED,
    jobs: int = 1,
    pca_dir: Path | None = None,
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

    if pca_dir is None:
        pca_dir = PCA_DEFAULT_DIR
        if not pca_dir.exists():
            reference_root = Path(output_dir) / "pca_reference"
            pca_dir = reference_root / "classification"
            if not pca_dir.exists():
                run_classification_pca(
                    cv_folds=cv_folds, jobs=jobs, seed=seed, data=data, output_dir=reference_root,
                )
    pca_dir = Path(pca_dir)
    pca_rows = load_verified_pca_rows(pca_dir, assignments)
    metadata_path = pca_dir / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    expected_pca = {
        "task": "classification", "model": "logistic_regression",
        "seed": seed, "cv_folds": cv_folds, "encoded_matrix": "dense",
        "selection_metric": "f1",
        "features": list(data.X_train.columns), "test_evaluated": False,
    }
    for key, expected in expected_pca.items():
        if metadata.get(key) != expected:
            raise ValueError(f"PCA metadata {key!r} does not match this experiment: {metadata_path}")
    comparison_grids = {"original": LR_GRID, "pca": {**LR_GRID, "reduce__n_components": PCA_THRESHOLDS}}
    for name, grid in comparison_grids.items():
        saved_grid = metadata.get("searches", {}).get(name, {}).get("search_space")
        if saved_grid != grid:
            raise ValueError(f"PCA reference uses a different {name} search grid: {metadata_path}")

    print(f"Searching LDA on {len(data.X_train):,} training rows", flush=True)
    lda_row, lda_trials, lda_pipeline = run_lda_search(
        data, folds, seed=seed, jobs=jobs
    )

    encoded_features = int(pca_rows.loc[pca_rows["variant"].eq("Original"), "output_features"].iloc[0])
    lda_row["encoded_features"] = encoded_features
    lda_trials["encoded_features"] = encoded_features
    comparison = pd.concat(
        [pca_rows, pd.DataFrame([lda_row])], ignore_index=True, sort=False
    )
    comparison = comparison.sort_values("cv_f1", ascending=False, kind="stable").reset_index(drop=True)

    comparison["selected_for_task"] = comparison.index == 0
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

    report = SearchReport(comparison, lda_trials, {("logistic_regression", "lda"): lda_pipeline}, {
        "lda": {"strategy": "grid", "search_space": LR_GRID, "evaluated_candidates": len(lda_trials)},
    })
    write_report(target_dir, report, data.X_train, data.X_test, folds, {
        "task": "classification_lda_comparison",
        "selection_metric": "maximum stratified grouped CV F1 (canceled=1)",
        "classification_threshold": 0.5,
        "cv_folds": cv_folds, "random_seed": seed,
        "reused_pca_dir": str(pca_dir), "selected_variant": winner_variant,
        "test_evaluated": evaluate_test,
        "artifact_path": str(artifact_path) if evaluate_test else None,
    })
    lda_trials.to_csv(target_dir / "lda_search_trials.csv", index=False)
    print(f"Reports saved to {target_dir}", flush=True)
    return comparison


def run_accuracy_comparison(
    *, cv_folds: int = 3, seed: int = SEED, jobs: int = 1,
    output_dir: Path = RESULTS_DIR, evaluate_test: bool = False,
    data: ClassificationData | None = None,
) -> pd.DataFrame:
    """Compare the previously selected accuracy settings on the same grouped folds."""
    if cv_folds < 2 or jobs < 1:
        raise ValueError("cv_folds must be >= 2 and jobs must be >= 1")
    if data is None:
        data = prepare_classification_data(load_data(), random_state=seed)
    folds = build_cv_folds(data, cv_folds, seed)
    settings = {
        "Original": {"model__C": 0.01, "model__class_weight": "balanced"},
        "PCA": {"reduce__n_components": 0.999, "reduce__whiten": False,
                "model__C": 0.01, "model__class_weight": "balanced"},
        "LDA": {"lda__solver": "eigen", "lda__shrinkage": 0.05,
                "model__C": 0.1, "model__class_weight": None},
    }
    original = build_original_classifier(seed)
    variants = {
        "Original": original.set_params(**settings["Original"]),
        "PCA": build_pca_pipeline(original).set_params(**settings["PCA"]),
        "LDA": build_lda_pipeline(seed).set_params(**settings["LDA"]),
    }
    scoring = {"accuracy": "accuracy", **classification_pca_scoring()}
    rows = []
    for variant, pipeline in variants.items():
        print(f"Evaluating {variant} with the selected accuracy settings", flush=True)
        scores = cross_validate(
            pipeline, data.X_train, data.y_train, cv=folds, scoring=scoring,
            n_jobs=jobs, pre_dispatch="n_jobs", error_score="raise",
        )
        summary = summarize_cv({metric: scores[f"test_{metric}"] for metric in scoring}, scoring)
        pipeline.fit(data.X_train, data.y_train)
        feature_count = pipeline[:-1].transform(data.X_train.iloc[:1]).shape[1]
        rows.append({
            "variant": variant, "output_features": feature_count, **summary,
            "mean_fold_fit_seconds": float(scores["fit_time"].mean()),
            "parameters": json.dumps(settings[variant], sort_keys=True),
        })

    trials = pd.DataFrame(rows)
    comparison = trials.sort_values(
        ["cv_accuracy", "cv_f1"], ascending=False, kind="stable",
    ).reset_index(drop=True)
    winner = str(comparison.loc[0, "variant"])
    target_dir = Path(output_dir) / "accuracy"
    if evaluate_test:
        target_dir = target_dir / "final"
        for metric, score in holdout_metrics(variants[winner], data.X_test, data.y_test).items():
            comparison.loc[0, metric] = score
        target_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(variants[winner], target_dir / "best_pipeline.joblib")

    report = SearchReport(
        comparison, trials,
        {("logistic_regression", name): pipe for name, pipe in variants.items()},
        {name: {"strategy": "fixed", "parameters": params} for name, params in settings.items()},
    )
    write_report(target_dir, report, data.X_train, data.X_test, folds, {
        "task": "classification_accuracy_comparison",
        "selection_metric": "mean grouped CV accuracy, then CV F1",
        "selected_variant": winner, "classification_threshold": 0.5,
        "cv_folds": cv_folds, "random_seed": seed, "test_evaluated": evaluate_test,
    })
    print(f"Selected by mean CV accuracy: {winner}", flush=True)
    print(f"Reports saved to {target_dir}", flush=True)
    return comparison


def print_comparison(comparison: pd.DataFrame) -> None:
    """Show the main metrics in the terminal while the CSV keeps the full report."""
    cv_columns = {
        "variant": "Representation",
        "output_features": "Features",
        "cv_f1": "F1 mean",
        "cv_f1_std": "F1 SD",
        "cv_precision": "Precision",
        "cv_recall": "Recall",
        "cv_roc_auc": "ROC AUC",
        "cv_average_precision": "Avg precision",
    }
    if "cv_accuracy" in comparison:
        cv_columns = {
            "variant": "Representation",
            "output_features": "Features",
            "cv_accuracy": "Accuracy",
            "cv_accuracy_std": "Accuracy SD",
            "cv_f1": "F1",
            "cv_precision": "Precision",
            "cv_recall": "Recall",
            "cv_roc_auc": "ROC AUC",
        }
    summary = comparison[list(cv_columns)].rename(columns=cv_columns)
    print("\nCancellation classification - cross-validation")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))

    if "test_f1" in comparison:
        test_columns = {
            "variant": "Representation",
            "test_accuracy": "Accuracy",
            "test_f1": "F1",
            "test_precision": "Precision",
            "test_recall": "Recall",
            "test_roc_auc": "ROC AUC",
            "test_pr_auc": "Avg precision",
        }
        holdout = comparison.loc[comparison["test_f1"].notna(), list(test_columns)]
        print("\nFinal holdout - selected model")
        print(holdout.rename(columns=test_columns).to_string(
            index=False, float_format=lambda value: f"{value:.4f}",
        ))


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
        help="Directory containing the classification PCA reports. Defaults to the standard PCA output or a fresh reference run.",
    )
    parser.add_argument(
        "--accuracy", action="store_true",
        help="Compare the selected Original, PCA, and LDA settings by mean CV accuracy.",
    )
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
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
    options = dict(cv_folds=args.cv_folds, seed=args.seed, jobs=args.jobs,
                   evaluate_test=args.evaluate_test, output_dir=args.output_dir)
    if args.accuracy:
        if args.pca_dir is not None:
            parser.error("--accuracy evaluates the selected PCA settings directly and cannot use --pca-dir.")
        result = run_accuracy_comparison(**options)
    else:
        result = run(pca_dir=args.pca_dir, **options)
    print_comparison(result)


if __name__ == "__main__":
    main()
