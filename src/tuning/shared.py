"""Shared cross-validation, candidate selection, and reporting."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, cross_validate
from sklearn.pipeline import Pipeline


@dataclass
class SearchReport:
    comparison: pd.DataFrame
    trials: pd.DataFrame
    pipelines: dict[tuple[str, str], Pipeline]
    search_plans: dict


def summarize_cv(scores: dict, scoring: dict) -> dict:
    """Report errors as positive numbers even when scikit-learn scores their negatives."""
    summary = {}
    for metric, scorer in scoring.items():
        values = np.asarray(scores[metric], dtype=float)
        if scorer.startswith("neg_"):
            values = -values
        summary[f"cv_{metric}"] = float(values.mean())
        summary[f"cv_{metric}_std"] = float(values.std())
        for fold, score in enumerate(values, start=1):
            summary[f"fold_{fold}_{metric}"] = float(score)
    return summary


def compare_pipelines(
    pipelines, spaces, grid_models, X, y, folds, scoring, selection, *,
    search_iterations, seed, jobs,
) -> SearchReport:
    """Compare fixed pipelines and tune only on the same training CV folds."""
    rows, trials, configured_pipelines, plans = [], [], {}, {}
    for name, baseline in pipelines.items():
        print(f"\n=== {name} ===", flush=True)
        space = spaces[name]
        baseline_settings = {key: baseline.get_params()[key] for key in space}
        start = time.perf_counter()
        scores = cross_validate(
            baseline, X, y, scoring=scoring, cv=folds, n_jobs=jobs,
            error_score="raise",
        )
        baseline_summary = summarize_cv(
            {metric: scores[f"test_{metric}"] for metric in scoring}, scoring
        )
        rows.append({
            "model": name, "version": "baseline", **baseline_summary,
            "mean_fold_fit_seconds": float(scores["fit_time"].mean()),
            "cv_wall_seconds": time.perf_counter() - start,
            "parameters": json.dumps(baseline_settings, sort_keys=True),
        })
        configured_pipelines[(name, "baseline")] = baseline
        print(f"Baseline CV {selection}: {baseline_summary[f'cv_{selection}']:.4f}", flush=True)

        options = dict(
            scoring=scoring, cv=folds, n_jobs=jobs, refit=False,
            error_score="raise", pre_dispatch="n_jobs",
        )
        combinations = int(np.prod([len(values) for values in space.values()]))
        if name in grid_models:
            strategy = "grid"
            search = GridSearchCV(baseline, space, **options)
        else:
            strategy = "randomized"
            search = RandomizedSearchCV(
                baseline, space, n_iter=min(search_iterations, combinations),
                random_state=seed, **options,
            )
        print(f"Running {strategy} search over {combinations} possible settings.", flush=True)
        start = time.perf_counter()
        search.fit(X, y)
        elapsed = time.perf_counter() - start
        results = search.cv_results_
        scores = np.asarray(results[f"mean_test_{selection}"])
        if not np.isfinite(scores).any():
            raise ValueError(f"{name} search did not produce any finite CV {selection} scores")
        best = int(np.argmax(np.where(np.isfinite(scores), scores, -np.inf)))
        plans[name] = {
            "strategy": strategy, "possible_candidates": combinations,
            "evaluated_candidates": len(results["params"]), "search_space": space,
        }

        for index, parameters in enumerate(results["params"]):
            summary = summarize_cv({
                metric: [results[f"split{fold}_test_{metric}"][index]
                         for fold in range(len(folds))]
                for metric in scoring
            }, scoring)
            trial = {
                "model": name, "candidate": index + 1, "strategy": strategy,
                "selected_for_model": index == best, **summary,
                "mean_fold_fit_seconds": float(results["mean_fit_time"][index]),
                "mean_fold_score_seconds": float(results["mean_score_time"][index]),
                "parameters": json.dumps(parameters, sort_keys=True),
            }
            trials.append(trial)
            if index == best:
                rows.append({
                    "model": name, "version": "tuned", **summary,
                    "mean_fold_fit_seconds": trial["mean_fold_fit_seconds"],
                    "cv_wall_seconds": elapsed, "parameters": trial["parameters"],
                })
        configured_pipelines[(name, "tuned")] = clone(baseline).set_params(**results["params"][best])
        best_score = scores[best]
        if scoring[selection].startswith("neg_"):
            best_score = -best_score
        print(f"Tuned CV {selection}: {best_score:.4f} | {results['params'][best]}", flush=True)

    comparison = pd.DataFrame(rows)
    metric = f"cv_{selection}"
    ascending = scoring[selection].startswith("neg_")
    baseline_scores = comparison.loc[comparison["version"].eq("baseline")].set_index("model")[metric]
    improvement = comparison[metric] - comparison["model"].map(baseline_scores)
    comparison["cv_improvement"] = -improvement if ascending else improvement
    # Baseline rows precede tuned rows for ties, so tuning must improve the score.
    comparison = comparison.sort_values(
        [metric, "version"], ascending=[ascending, True], kind="stable"
    ).reset_index(drop=True)
    return SearchReport(comparison, pd.DataFrame(trials), configured_pipelines, plans)


def build_split_assignments(X_train, X_test, folds) -> pd.DataFrame:
    """Give each prepared row its partition and, for training rows, its validation fold."""
    cv_fold = np.zeros(len(X_train), dtype=int)
    for number, (_, validation) in enumerate(folds, start=1):
        if np.unique(validation).size != len(validation) or np.any(cv_fold[validation]):
            raise ValueError("A training row belongs to more than one validation fold")
        cv_fold[validation] = number
    if not np.all(cv_fold):
        raise ValueError("Every training row must belong to a validation fold")
    assignments = pd.DataFrame({
        "prepared_row": X_train.index.append(X_test.index),
        "split": ["train"] * len(X_train) + ["holdout"] * len(X_test),
        "validation_fold": pd.array([*cv_fold, *([pd.NA] * len(X_test))], dtype="Int64"),
    })
    if not assignments["prepared_row"].is_unique:
        raise ValueError("Training and holdout prepared rows must be unique and disjoint")
    return assignments.sort_values("prepared_row").reset_index(drop=True)


def write_report(
    output_dir: Path, report: SearchReport, X_train, X_test, folds, metadata: dict,
) -> None:
    """Save scores, candidate settings, and the split needed to reproduce them."""
    assignments = build_split_assignments(X_train, X_test, folds)
    output_dir.mkdir(parents=True, exist_ok=True)
    report.comparison.to_csv(output_dir / "comparison.csv", index=False)
    report.trials.to_csv(output_dir / "search_trials.csv", index=False)
    assignments.to_csv(output_dir / "split_assignments.csv", index=False)
    manifest = {
        **metadata,
        "train_rows": len(X_train),
        "holdout_rows": len(X_test),
        "features": list(X_train.columns),
        "searches": report.search_plans,
        "versions": {name: version(name) for name in ("pandas", "numpy", "scikit-learn", "xgboost")},
    }
    (output_dir / "metadata.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def add_tuning_arguments(parser, seed: int) -> None:
    parser.add_argument("--cv-folds", type=int, default=3)
    parser.add_argument(
        "--search-iterations", type=int, default=12,
        help="Candidate budget per randomized search. Linear models use a full grid.",
    )
    parser.add_argument("--seed", type=int, default=seed)
    parser.add_argument("--jobs", type=int, default=1, help="Number of concurrent CV fits")
    holdout = parser.add_mutually_exclusive_group()
    holdout.add_argument(
        "--evaluate-test", action="store_true",
        help="Evaluate the final holdout and save the selected fitted pipeline.",
    )
    holdout.add_argument("--skip-test", action="store_false", dest="evaluate_test",
                         help="Run CV only (the default).")
    parser.set_defaults(evaluate_test=False)


def validate_tuning_options(cv_folds: int, search_iterations: int, jobs: int) -> None:
    if cv_folds < 2 or search_iterations < 1 or jobs < 1:
        raise ValueError("cv_folds must be >= 2; search_iterations and jobs must be >= 1")


def finish_experiment(
    report, data, folds, *, holdout_metrics, evaluate_test, output_dir,
    artifact, metadata,
) -> pd.DataFrame:
    """Freeze the CV ranking, then optionally score the holdout for final reporting."""
    comparison = report.comparison
    winner = tuple(comparison.loc[0, ["model", "version"]])
    print(f"Selected by training CV: {winner[0]} ({winner[1]})", flush=True)

    if evaluate_test:
        # The ranking and winner stay fixed while final holdout metrics are recorded.
        for index, row in comparison.iterrows():
            pipeline = report.pipelines[(row["model"], row["version"])]
            start = time.perf_counter()
            pipeline.fit(data.X_train, data.y_train)
            comparison.loc[index, "final_fit_seconds"] = time.perf_counter() - start
            metrics = holdout_metrics(pipeline, data.X_test, data.y_test)
            for metric, value in metrics.items():
                comparison.loc[index, metric] = value
        artifact.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(report.pipelines[winner], artifact)
    else:
        output_dir = output_dir / "tuning"

    write_report(output_dir, report, data.X_train, data.X_test, folds, {
        **metadata, "selected_model": winner[0], "selected_version": winner[1],
        "test_evaluated": evaluate_test,
    })
    print(f"Reports saved to {output_dir}", flush=True)
    return comparison
