import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .data_service import ROOT

logger = logging.getLogger(__name__)
OUTPUT = ROOT / "outputs"
TASKS = ("regression", "classification", "clustering")
PRIMARY_METRICS = {"regression": "cv_mae", "classification": "cv_f1", "clustering": "silhouette"}
PLOTS = {
    "clusters_pca_2d.png": "K-Means clusters in two PCA dimensions",
    "kmeans_elbow_silhouette.png": "K-Means elbow and silhouette scores",
    "agglomerative_dendrogram.png": "Agglomerative dendrogram",
}


def read_csv(path: Path) -> list[dict]:
    try:
        table = pd.read_csv(path).replace([np.inf, -np.inf], np.nan)
    except FileNotFoundError:
        return []
    except (OSError, ValueError):
        logger.warning("Unable to read saved report %s", path)
        return []
    return table.astype(object).where(table.notna(), None).to_dict("records")


def read_manifest(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"), parse_constant=lambda _: None)
        return data if isinstance(data, dict) else {}
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        logger.warning("Unable to read saved metadata %s", path)
        return {}


def report(path: Path, title: str, name_key: str = "model") -> dict | None:
    rows = [row for row in read_csv(path) if row.get(name_key)]
    if not rows:
        return None
    return {
        "title": title,
        "source": str(path.relative_to(ROOT)),
        "metadata": read_manifest(path.with_name("metadata.json")),
        "rows": rows,
    }


def supervised_reports(task: str) -> list[dict]:
    folder = OUTPUT / task
    final = report(folder / "comparison.csv", "Final evaluation")
    tuning = report(folder / "tuning/comparison.csv", "Tuning comparison")
    baseline = None
    if task == "classification":
        if tuning is None:
            tuning = report(folder / "tuning/comparison_classification.csv", "Saved tuning comparison")
        baseline = report(
            folder / "baseline/baseline_comparison_classification.csv", "Separate baseline experiment"
        )
    return [item for item in (final, tuning, baseline) if item is not None]


def supervised_selection(task: str, reports: list[dict]) -> dict | None:
    if not reports:
        return None
    experiment = reports[0]
    metadata, rows = experiment["metadata"], experiment["rows"]
    model, version = metadata.get("selected_model"), metadata.get("selected_version")
    metric = PRIMARY_METRICS[task]
    if model:
        row = next((row for row in rows if row.get("model") == model and (
            not version or row.get("version") == version
        )), None)
        if row is not None:
            return {
                "model": model, "version": row.get("version"),
                "basis": "Documented selection", "metrics": row,
                "source": experiment["source"],
            }
    # The legacy CSV has scores but no manifest that confirms a final selection.
    ranked = [row for row in rows if isinstance(row.get(metric, row.get(f"{metric}_mean")), (int, float))]
    if not ranked:
        return None
    best = min if task == "regression" else max
    row = best(ranked, key=lambda row: row.get(metric, row.get(f"{metric}_mean")))
    return {
        "model": row["model"], "version": row.get("version"),
        "basis": "CV leader", "metrics": row, "source": experiment["source"],
    }


def task_results(task: str) -> dict:
    if task != "clustering":
        reports = supervised_reports(task)
        return {
            "reports": reports,
            "selection": supervised_selection(task, reports),
            "message": None if reports else f"No saved {task} comparison was found under outputs/{task}/.",
        }

    comparison = report(
        OUTPUT / "clustering/clustering_baseline_vs_tuned.csv", "Algorithm comparison", "algorithm"
    )
    profiles = read_csv(OUTPUT / "clustering/cluster_profiles.csv")
    selected = next((
        row for row in (comparison["rows"] if comparison else [])
        if row.get("algorithm") == "kmeans" and row.get("stage") == "tuned"
    ), None)
    return {
        "reports": [comparison] if comparison else [],
        "profiles": profiles,
        "selection": {
            "model": selected["algorithm"], "version": selected["stage"],
            "basis": "Used for saved cluster profiles", "metrics": selected,
            "source": comparison["source"],
        } if selected and profiles else None,
        "message": None if comparison else "No saved clustering comparison was found.",
    }


def tuning_results() -> dict:
    files = {
        "regression": ("regression/tuning/search_trials.csv", "regression/search_trials.csv"),
        "classification": (
            "classification/tuning/search_trials.csv",
            "classification/tuning/search_trials_searchtrials.csv", "classification/search_trials.csv",
        ),
        "clustering": ("clustering/clustering_search_trials.csv",),
    }
    return {
        task: [
            {"source": f"outputs/{path}", "rows": rows}
            for path in paths if (rows := read_csv(OUTPUT / path))
        ]
        for task, paths in files.items()
    }


def visualization() -> dict:
    figures = [
        {"title": title, "url": f"/api/clustering/visualization/{filename}"}
        for filename, title in PLOTS.items() if (OUTPUT / "clustering" / filename).is_file()
    ]
    return {
        "figures": figures,
        "message": None if figures else "No saved clustering visualizations were found.",
    }
