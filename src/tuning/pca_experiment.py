"""Run paired supervised PCA experiments and write training-only evidence."""

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

from src.tuning.shared import SearchReport, summarize_cv, write_report

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "outputs" / "pca"
ACCURACY_OUTPUT_DIR = ROOT / "outputs" / "pca_accuracy"
PCA_ARTIFACTS = {
    "classification": ROOT / "artifacts" / "classification_pca_pipeline.joblib",
    "regression": ROOT / "artifacts" / "adr_pca_pipeline.joblib",
}
SEED = 382
PCA_THRESHOLDS = [0.80, 0.90, 0.95]
CLASSIFICATION_PCA_THRESHOLDS = [*PCA_THRESHOLDS, 0.99]
LOGISTIC_GRID = {
    "model__C": [0.01, 0.1, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0],
    "model__class_weight": [None, "balanced"],
}


def pca_arguments(description: str, *, allow_accuracy: bool = False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--cv-folds", type=int, default=3)
    parser.add_argument("--jobs", type=int, default=1, help="Number of concurrent CV fits")
    parser.add_argument("--sample-rows", type=int, help="Check the workflow on a training-only sample")
    parser.add_argument("--output-dir", type=Path, help="Override the PCA report directory")
    if allow_accuracy:
        parser.add_argument(
            "--accuracy", action="store_true",
            help="Use the extended PCA grid and select by grouped CV accuracy.",
        )
    args = parser.parse_args()
    if args.cv_folds < 2 or args.jobs < 1:
        parser.error("--cv-folds must be at least 2 and --jobs must be positive")
    if args.sample_rows is not None and args.sample_rows < 1:
        parser.error("--sample-rows must be positive")
    if args.output_dir is None:
        base_dir = ACCURACY_OUTPUT_DIR if getattr(args, "accuracy", False) else OUTPUT_DIR
        args.output_dir = base_dir if args.sample_rows is None else base_dir / f"smoke_{args.sample_rows}"
    return args


def sample_training(X, y, folds, sample_rows, *, classification, seed=SEED):
    """Sample from the training partition and preserve each selected row's fold."""
    if sample_rows is None:
        return X, y, folds

    positions = np.sort(
        np.random.default_rng(seed).choice(len(X), size=min(sample_rows, len(X)), replace=False)
    )
    restricted_folds = [
        (np.flatnonzero(np.isin(positions, train)),
         np.flatnonzero(np.isin(positions, validation)))
        for train, validation in folds
    ]
    X_sample, y_sample = X.iloc[positions], y.iloc[positions]
    for train, validation in restricted_folds:
        if len(train) < 2 or len(validation) < 2:
            raise ValueError("Each sampled fold needs at least two train and validation rows. Increase --sample-rows.")
        if classification and (y_sample.iloc[train].nunique() != 2 or y_sample.iloc[validation].nunique() != 2):
            raise ValueError("Each sampled classification fold needs both labels. Increase --sample-rows.")
    return X_sample, y_sample, restricted_folds


def save_variance_plot(output_dir, task, pipeline, X_train):
    """Use the refitted PCA pipeline's encoding and plot the full training spectrum."""
    selected = pipeline.named_steps["reduce"]
    encoded = pipeline.named_steps["preprocessor"].transform(X_train)
    spectrum = PCA(svd_solver="full").fit(encoded)
    components = np.arange(1, len(spectrum.explained_variance_ratio_) + 1)
    cumulative = spectrum.explained_variance_ratio_.cumsum()
    selected_count = int(selected.n_components_)
    actual_variance = float(selected.explained_variance_ratio_.sum())

    fig = Figure(figsize=(8, 4.8), layout="constrained")
    ax = fig.subplots()
    ax.plot(components, cumulative, color="#19647e", linewidth=2)
    ax.axhline(selected.n_components, color="#92401b", ls="--",
               label=f"Selected threshold {selected.n_components:.1%}")
    ax.axvline(selected_count, color="#64748b", ls=":", linewidth=1)
    ax.scatter(selected_count, actual_variance, color="#92401b", zorder=3,
               label=f"{selected_count} components, {actual_variance:.1%} retained")
    ax.set(title=f"{task.capitalize()} PCA explained variance",
           xlabel="Principal components retained", ylabel="Cumulative explained variance")
    ax.set_ylim(0, 1.04)
    ax.yaxis.set_major_formatter("{x:.0%}")
    ax.grid(alpha=0.2)
    ax.legend(loc="lower right")
    fig.savefig(output_dir / "explained_variance.png", dpi=160)


def build_pca_pipeline(original: Pipeline) -> Pipeline:
    """Use the experiment's dense preprocessor and full SVD for inference too."""
    return Pipeline([
        ("preprocessor", clone(original.named_steps["preprocessor"])),
        ("reduce", PCA(svd_solver="full")),
        ("model", clone(original.named_steps["model"])),
    ])


def classification_pca_scoring() -> dict:
    from src.classification.classification import SCORING

    metrics = {name: SCORING[name] for name in ("f1", "precision", "recall", "roc_auc")}
    return {**metrics, "average_precision": SCORING["pr_auc"]}


def build_original_classifier(seed: int = SEED) -> Pipeline:
    from sklearn.linear_model import LogisticRegression
    from src.classification.preprocessing import build_classification_preprocessor

    return Pipeline([
        ("preprocessor", build_classification_preprocessor().set_params(sparse_threshold=0)),
        ("model", LogisticRegression(max_iter=1500, random_state=seed)),
    ])


def run_classification_pca(*, cv_folds=3, jobs=1, sample_rows=None, output_dir=None,
                           seed=SEED, data=None, accuracy=False, save_artifact=False):
    """Run the linear experiment independently of the production tree-model registry."""
    from src.classification.preprocessing import prepare_classification_data
    from src.classification.classification import build_cv_folds
    from src.data.loader import load_data

    if data is None:
        data = prepare_classification_data(load_data(), random_state=seed)
    if output_dir is None:
        output_dir = ACCURACY_OUTPUT_DIR if accuracy else OUTPUT_DIR
    scoring = classification_pca_scoring()
    model_grid = LOGISTIC_GRID
    pca_grid = None
    if accuracy:
        scoring = {"accuracy": "accuracy", **scoring}
        model_grid = {**LOGISTIC_GRID, "model__C": [0.01, 0.1, 1.0, 10.0]}
        pca_grid = {
            "reduce__n_components": [0.95, 0.97, 0.99, 0.999],
            "reduce__whiten": [False, True],
        }
    elif pca_grid is None:
        pca_grid = {
            "reduce__n_components": CLASSIFICATION_PCA_THRESHOLDS,
        }
    return run_pca_experiment(
        task="classification", model_name="logistic_regression",
        pipeline=build_original_classifier(seed), model_grid=model_grid,
        data=data, folds=build_cv_folds(data, cv_folds, seed),
        scoring=scoring, selection="accuracy" if accuracy else "f1",
        output_dir=output_dir, jobs=jobs, sample_rows=sample_rows, seed=seed,
        pca_grid=pca_grid, save_artifact=save_artifact,
    )


def run_pca_experiment(
    *, task, model_name, pipeline, model_grid, data, folds, scoring, selection,
    output_dir, jobs, sample_rows, seed=SEED, pca_grid=None, save_artifact=False,
):
    """Apply identical folds and model grids to original and PCA representations."""
    if save_artifact and sample_rows is not None:
        raise ValueError("Cannot save a PCA artifact from a sampled training run.")

    X_train, y_train, folds = sample_training(
        data.X_train, data.y_train, folds, sample_rows, classification=task == "classification", seed=seed,
    )
    original = clone(pipeline).set_params(preprocessor__sparse_threshold=0)
    pca = build_pca_pipeline(original)
    reduction_grid = pca_grid if pca_grid is not None else {"reduce__n_components": PCA_THRESHOLDS}
    grids = {"original": model_grid, "pca": {**model_grid, **reduction_grid}}
    rows, trials, fitted = [], [], {}

    for representation, estimator in (("original", original), ("pca", pca)):
        print(f"{task}: searching {representation} on {len(X_train):,} training rows", flush=True)
        search = GridSearchCV(
            estimator, grids[representation], scoring=scoring, refit=selection, cv=folds,
            n_jobs=jobs, pre_dispatch="n_jobs", error_score="raise",
        )
        started = time.perf_counter()
        search.fit(X_train, y_train)
        elapsed = time.perf_counter() - started
        results = search.cv_results_
        best = search.best_estimator_
        fitted[(model_name, representation)] = best
        for index, params in enumerate(results["params"]):
            summary = summarize_cv({
                metric: [results[f"split{fold}_test_{metric}"][index]
                         for fold in range(len(folds))]
                for metric in scoring
            }, scoring)
            trial = {
                "task": task, "model": model_name, "representation": representation,
                "candidate": index + 1, "selected_for_representation": index == search.best_index_,
                **summary,
                "mean_fold_fit_seconds": float(results["mean_fit_time"][index]),
                "std_fold_fit_seconds": float(results["std_fit_time"][index]),
                "mean_fold_score_seconds": float(results["mean_score_time"][index]),
                "parameters": json.dumps(params, sort_keys=True),
            }
            trials.append(trial)
            if index == search.best_index_:
                feature_count = len(best.named_steps["preprocessor"].get_feature_names_out())
                reduction = best.named_steps.get("reduce")
                rows.append({
                    **trial, "encoded_features": feature_count,
                    "output_features": feature_count if reduction is None else int(reduction.n_components_),
                    "variance_threshold": None if reduction is None else float(reduction.n_components),
                    "variance_retained": None if reduction is None else float(reduction.explained_variance_ratio_.sum()),
                    "search_seconds": elapsed, "training_refit_seconds": search.refit_time_,
                })

    comparison = pd.DataFrame(rows)
    winner = comparison[f"cv_{selection}"].idxmin() if scoring[selection].startswith("neg_") else (
        comparison[f"cv_{selection}"].idxmax()
    )
    comparison["selected_for_task"] = comparison.index == winner
    task_dir = output_dir / task
    report = SearchReport(comparison, pd.DataFrame(trials), fitted)
    write_report(task_dir, report)
    save_variance_plot(task_dir, task, fitted[(model_name, "pca")], X_train)
    if save_artifact:
        artifact_path = PCA_ARTIFACTS[task]
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(fitted[(model_name, "pca")], artifact_path)
        print(f"Saved fitted PCA pipeline to {artifact_path}", flush=True)
    print(f"Reports saved to {task_dir}", flush=True)
    return comparison


def main():
    from src.tuning.regression.pca import run as run_regression

    args = pca_arguments("Compare original features and supervised PCA pipelines on City Hotel H2")
    comparison = pd.concat([
        run_regression(**vars(args), save_artifact=args.sample_rows is None),
        run_classification_pca(**vars(args), save_artifact=args.sample_rows is None),
    ], ignore_index=True)
    comparison.to_csv(args.output_dir / "comparison.csv", index=False)
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()
