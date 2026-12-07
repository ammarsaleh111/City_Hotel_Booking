"""Systematic unsupervised hyperparameter search for City Hotel (H2) clustering.

Covers K-Means (full dataset), Agglomerative Clustering (reproducible sample),
and DBSCAN (reproducible sample) using internal metrics only:
Silhouette Score, Davies-Bouldin Index, and Calinski-Harabasz Index.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

from src.clustering.preprocessing import (
    RANDOM_STATE,
    ROOT_DIR,
    fit_transform_clustering_data,
    load_h2_cleaned,
)

OUTPUTS_DIR = ROOT_DIR / "outputs" / "clustering"

DEFAULT_AGG_SAMPLE_SIZE = 5000
DEFAULT_DBSCAN_SAMPLE_SIZE = 10000
DEFAULT_SILHOUETTE_SAMPLE_SIZE = 10000

KMEANS_BASELINE_PARAMS: dict[str, Any] = {
    "n_clusters": 3,
    "init": "k-means++",
    "n_init": 10,
}
AGGLOMERATIVE_BASELINE_PARAMS: dict[str, Any] = {
    "n_clusters": 3,
    "linkage": "ward",
}
DBSCAN_BASELINE_PARAMS: dict[str, Any] = {
    "eps": 1.5,
    "min_samples": 10,
}

KMEANS_K_GRID: list[int] = [2, 3, 4, 5, 6, 7, 8]
AGGLOMERATIVE_K_GRID: list[int] = [2, 3, 4, 5, 6]
AGGLOMERATIVE_LINKAGE_GRID: list[str] = ["ward", "complete", "average"]
DBSCAN_EPS_GRID: list[float] = [0.8, 1.2, 1.5, 2.0, 2.5]
DBSCAN_MIN_SAMPLES_GRID: list[int] = [10, 20, 50]


def get_sample_indices(
    n_rows: int,
    sample_size: int,
    random_state: int = RANDOM_STATE,
) -> np.ndarray:
    """Return reproducible random row indices without replacement."""
    n = min(int(sample_size), int(n_rows))
    rng = np.random.default_rng(random_state)
    return rng.choice(n_rows, size=n, replace=False)


def compute_internal_metrics(
    X: np.ndarray,
    labels: np.ndarray,
    silhouette_sample_size: int = DEFAULT_SILHOUETTE_SAMPLE_SIZE,
    random_state: int = RANDOM_STATE,
    ignore_noise: bool = False,
) -> dict[str, Any]:
    """Compute Silhouette, Davies-Bouldin, and Calinski-Harabasz scores.

    When ignore_noise=True (DBSCAN), label -1 is excluded from cluster counts
    and metric calculations while its share is recorded in noise_pct.
    """
    labels_arr = np.asarray(labels)
    if ignore_noise:
        noise_mask = labels_arr == -1
        noise_pct = float(noise_mask.mean() * 100.0)
        valid_mask = ~noise_mask
        X_eval = X[valid_mask]
        labels_eval = labels_arr[valid_mask]
    else:
        noise_pct = 0.0
        X_eval = X
        labels_eval = labels_arr

    unique_clusters = np.unique(labels_eval)
    n_clusters_found = int(len(unique_clusters))

    if n_clusters_found < 2 or len(labels_eval) <= n_clusters_found:
        return {
            "n_clusters_found": n_clusters_found,
            "noise_pct": round(noise_pct, 2),
            "silhouette": np.nan,
            "davies_bouldin": np.nan,
            "calinski_harabasz": np.nan,
            "valid": False,
        }

    sil_n = min(int(silhouette_sample_size), len(X_eval))
    sil = float(
        silhouette_score(
            X_eval,
            labels_eval,
            sample_size=sil_n if sil_n < len(X_eval) else None,
            random_state=random_state,
        )
    )
    db = float(davies_bouldin_score(X_eval, labels_eval))
    ch = float(calinski_harabasz_score(X_eval, labels_eval))

    return {
        "n_clusters_found": n_clusters_found,
        "noise_pct": round(noise_pct, 2),
        "silhouette": round(sil, 4),
        "davies_bouldin": round(db, 4),
        "calinski_harabasz": round(ch, 2),
        "valid": True,
    }


def evaluate_kmeans(
    X_full: np.ndarray,
    params: dict[str, Any],
    silhouette_sample_size: int = DEFAULT_SILHOUETTE_SAMPLE_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[KMeans, np.ndarray, dict[str, Any]]:
    """Fit K-Means on the full dataset and compute internal metrics."""
    start = time.perf_counter()
    model = KMeans(
        n_clusters=int(params["n_clusters"]),
        init=params.get("init", "k-means++"),
        n_init=int(params.get("n_init", 10)),
        random_state=random_state,
    )
    labels = model.fit_predict(X_full)
    metrics = compute_internal_metrics(
        X_full,
        labels,
        silhouette_sample_size=silhouette_sample_size,
        random_state=random_state,
        ignore_noise=False,
    )
    runtime_sec = round(time.perf_counter() - start, 3)

    record = {
        "algorithm": "kmeans",
        "parameters": json.dumps(params, sort_keys=True),
        "n_clusters_param": int(params["n_clusters"]),
        "linkage": None,
        "eps": None,
        "min_samples": None,
        "n_samples_fitted": int(len(X_full)),
        "inertia": round(float(model.inertia_), 2),
        "runtime_sec": runtime_sec,
        **metrics,
    }
    return model, labels, record


def evaluate_agglomerative(
    X_sample: np.ndarray,
    params: dict[str, Any],
    silhouette_sample_size: int = DEFAULT_SILHOUETTE_SAMPLE_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[AgglomerativeClustering, np.ndarray, dict[str, Any]]:
    """Fit Agglomerative Clustering on a reproducible sample."""
    start = time.perf_counter()
    model = AgglomerativeClustering(
        n_clusters=int(params["n_clusters"]),
        linkage=str(params["linkage"]),
    )
    labels = model.fit_predict(X_sample)
    metrics = compute_internal_metrics(
        X_sample,
        labels,
        silhouette_sample_size=silhouette_sample_size,
        random_state=random_state,
        ignore_noise=False,
    )
    runtime_sec = round(time.perf_counter() - start, 3)

    record = {
        "algorithm": "agglomerative",
        "parameters": json.dumps(params, sort_keys=True),
        "n_clusters_param": int(params["n_clusters"]),
        "linkage": str(params["linkage"]),
        "eps": None,
        "min_samples": None,
        "n_samples_fitted": int(len(X_sample)),
        "inertia": np.nan,
        "runtime_sec": runtime_sec,
        **metrics,
    }
    return model, labels, record


def evaluate_dbscan(
    X_sample: np.ndarray,
    params: dict[str, Any],
    silhouette_sample_size: int = DEFAULT_SILHOUETTE_SAMPLE_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[DBSCAN, np.ndarray, dict[str, Any]]:
    """Fit DBSCAN on a reproducible sample and score non-noise points."""
    start = time.perf_counter()
    model = DBSCAN(
        eps=float(params["eps"]),
        min_samples=int(params["min_samples"]),
        n_jobs=-1,
    )
    labels = model.fit_predict(X_sample)
    metrics = compute_internal_metrics(
        X_sample,
        labels,
        silhouette_sample_size=silhouette_sample_size,
        random_state=random_state,
        ignore_noise=True,
    )
    runtime_sec = round(time.perf_counter() - start, 3)

    record = {
        "algorithm": "dbscan",
        "parameters": json.dumps(params, sort_keys=True),
        "n_clusters_param": None,
        "linkage": None,
        "eps": float(params["eps"]),
        "min_samples": int(params["min_samples"]),
        "n_samples_fitted": int(len(X_sample)),
        "inertia": np.nan,
        "runtime_sec": runtime_sec,
        **metrics,
    }
    return model, labels, record


def _select_best_record(
    records: list[dict[str, Any]],
    max_preferred_noise_pct: float | None = None,
) -> dict[str, Any] | None:
    """Pick the best valid trial: highest Silhouette, then lowest DB, highest CH."""
    valid = [r for r in records if r["valid"] and np.isfinite(r["silhouette"])]
    if not valid:
        return None

    candidates = valid
    if max_preferred_noise_pct is not None:
        low_noise = [r for r in valid if r["noise_pct"] < max_preferred_noise_pct]
        if low_noise:
            candidates = low_noise

    return max(
        candidates,
        key=lambda r: (
            r["silhouette"],
            -r["davies_bouldin"],
            r["calinski_harabasz"],
        ),
    )


def tune_kmeans(
    X_full: np.ndarray,
    k_values: list[int] | None = None,
    silhouette_sample_size: int = DEFAULT_SILHOUETTE_SAMPLE_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[list[dict[str, Any]], dict[str, Any], KMeans, np.ndarray]:
    """Sweep k on the full dataset and return all trials plus the optimal model."""
    grid = k_values or KMEANS_K_GRID
    records: list[dict[str, Any]] = []
    fitted: dict[int, tuple[KMeans, np.ndarray]] = {}

    for k in grid:
        params = {"n_clusters": int(k), "init": "k-means++", "n_init": 10}
        model, labels, rec = evaluate_kmeans(
            X_full,
            params,
            silhouette_sample_size=silhouette_sample_size,
            random_state=random_state,
        )
        records.append(rec)
        fitted[int(k)] = (model, labels)

    best = _select_best_record(records)
    if best is None:
        raise RuntimeError("No valid K-Means configuration found during tuning.")

    best_k = int(best["n_clusters_param"])
    best_model, best_labels = fitted[best_k]
    return records, best, best_model, best_labels


def tune_agglomerative(
    X_sample: np.ndarray,
    k_values: list[int] | None = None,
    linkages: list[str] | None = None,
    silhouette_sample_size: int = DEFAULT_SILHOUETTE_SAMPLE_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Grid-search n_clusters and linkage for Agglomerative Clustering."""
    ks = k_values or AGGLOMERATIVE_K_GRID
    methods = linkages or AGGLOMERATIVE_LINKAGE_GRID
    records: list[dict[str, Any]] = []

    for method in methods:
        for k in ks:
            params = {"n_clusters": int(k), "linkage": method}
            _, _, rec = evaluate_agglomerative(
                X_sample,
                params,
                silhouette_sample_size=silhouette_sample_size,
                random_state=random_state,
            )
            records.append(rec)

    best = _select_best_record(records)
    if best is None:
        raise RuntimeError("No valid Agglomerative configuration found during tuning.")
    return records, best


def tune_dbscan(
    X_sample: np.ndarray,
    eps_values: list[float] | None = None,
    min_samples_values: list[int] | None = None,
    silhouette_sample_size: int = DEFAULT_SILHOUETTE_SAMPLE_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Grid-search eps and min_samples for DBSCAN, handling <2 cluster trials safely."""
    eps_grid = eps_values or DBSCAN_EPS_GRID
    ms_grid = min_samples_values or DBSCAN_MIN_SAMPLES_GRID
    records: list[dict[str, Any]] = []

    for eps in eps_grid:
        for ms in ms_grid:
            params = {"eps": float(eps), "min_samples": int(ms)}
            _, _, rec = evaluate_dbscan(
                X_sample,
                params,
                silhouette_sample_size=silhouette_sample_size,
                random_state=random_state,
            )
            records.append(rec)

    best = _select_best_record(records, max_preferred_noise_pct=50.0)
    if best is None:
        best = max(records, key=lambda r: (r["n_clusters_found"], -r["noise_pct"]))
    return records, best


def run_clustering_tuning(
    X_full: np.ndarray,
    agg_sample_size: int = DEFAULT_AGG_SAMPLE_SIZE,
    dbscan_sample_size: int = DEFAULT_DBSCAN_SAMPLE_SIZE,
    silhouette_sample_size: int = DEFAULT_SILHOUETTE_SAMPLE_SIZE,
    random_state: int = RANDOM_STATE,
    agg_indices: np.ndarray | None = None,
    dbscan_indices: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run hyperparameter tuning for all 3 clustering algorithms."""
    if agg_indices is None:
        agg_indices = get_sample_indices(len(X_full), agg_sample_size, random_state)
    if dbscan_indices is None:
        dbscan_indices = get_sample_indices(
            len(X_full), dbscan_sample_size, random_state
        )

    X_agg = X_full[agg_indices]
    X_dbscan = X_full[dbscan_indices]

    print(
        f"[Tuning] K-Means (full n={len(X_full):,}, k={KMEANS_K_GRID})...",
        flush=True,
    )
    kmeans_records, best_kmeans, best_kmeans_model, best_kmeans_labels = tune_kmeans(
        X_full,
        silhouette_sample_size=silhouette_sample_size,
        random_state=random_state,
    )

    print(
        f"[Tuning] Agglomerative (sample n={len(X_agg):,}, "
        f"k={AGGLOMERATIVE_K_GRID}, linkage={AGGLOMERATIVE_LINKAGE_GRID})...",
        flush=True,
    )
    agg_records, best_agg = tune_agglomerative(
        X_agg,
        silhouette_sample_size=silhouette_sample_size,
        random_state=random_state,
    )

    print(
        f"[Tuning] DBSCAN (sample n={len(X_dbscan):,}, "
        f"eps={DBSCAN_EPS_GRID}, min_samples={DBSCAN_MIN_SAMPLES_GRID})...",
        flush=True,
    )
    dbscan_records, best_dbscan = tune_dbscan(
        X_dbscan,
        silhouette_sample_size=silhouette_sample_size,
        random_state=random_state,
    )

    all_records = kmeans_records + agg_records + dbscan_records
    trials_df = pd.DataFrame(all_records)
    kmeans_trials_df = pd.DataFrame(kmeans_records)

    return {
        "trials_df": trials_df,
        "kmeans_trials_df": kmeans_trials_df,
        "best_records": {
            "kmeans": best_kmeans,
            "agglomerative": best_agg,
            "dbscan": best_dbscan,
        },
        "best_kmeans_model": best_kmeans_model,
        "best_kmeans_labels": best_kmeans_labels,
        "agg_indices": agg_indices,
        "dbscan_indices": dbscan_indices,
    }


def run_tuning_cli(
    data_path: Path | str | None = None,
    agg_sample_size: int = DEFAULT_AGG_SAMPLE_SIZE,
    dbscan_sample_size: int = DEFAULT_DBSCAN_SAMPLE_SIZE,
    silhouette_sample_size: int = DEFAULT_SILHOUETTE_SAMPLE_SIZE,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Standalone entry point for `python main.py tune --task clustering`."""
    df = load_h2_cleaned(data_path)
    X_full, _, _, _ = fit_transform_clustering_data(df)
    results = run_clustering_tuning(
        X_full,
        agg_sample_size=agg_sample_size,
        dbscan_sample_size=dbscan_sample_size,
        silhouette_sample_size=silhouette_sample_size,
        random_state=random_state,
    )

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    trials_path = OUTPUTS_DIR / "clustering_search_trials.csv"
    results["trials_df"].to_csv(trials_path, index=False)

    best_summary = {
        algo: {
            "parameters": json.loads(rec["parameters"]),
            "n_clusters_found": rec["n_clusters_found"],
            "noise_pct": rec["noise_pct"],
            "silhouette": None if pd.isna(rec["silhouette"]) else rec["silhouette"],
            "davies_bouldin": (
                None if pd.isna(rec["davies_bouldin"]) else rec["davies_bouldin"]
            ),
            "calinski_harabasz": (
                None if pd.isna(rec["calinski_harabasz"]) else rec["calinski_harabasz"]
            ),
        }
        for algo, rec in results["best_records"].items()
    }
    best_path = OUTPUTS_DIR / "best_clustering_params.json"
    best_path.write_text(json.dumps(best_summary, indent=2), encoding="utf-8")

    print(f"\nSaved all search trials to: {trials_path}")
    print(f"Saved best parameters to:   {best_path}")
    best_df = pd.DataFrame(results["best_records"].values())[
        [
            "algorithm",
            "parameters",
            "n_clusters_found",
            "noise_pct",
            "silhouette",
            "davies_bouldin",
            "calinski_harabasz",
            "runtime_sec",
        ]
    ]
    print("\nBest tuned configurations per algorithm:")
    print(best_df.to_string(index=False))
    return results["trials_df"]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Hyperparameter tuning for City Hotel (H2) clustering"
    )
    parser.add_argument("--data-path", type=str, default=None)
    parser.add_argument("--agg-sample", type=int, default=DEFAULT_AGG_SAMPLE_SIZE)
    parser.add_argument("--dbscan-sample", type=int, default=DEFAULT_DBSCAN_SAMPLE_SIZE)
    parser.add_argument(
        "--sil-sample", type=int, default=DEFAULT_SILHOUETTE_SAMPLE_SIZE
    )
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    args = parser.parse_args()

    run_tuning_cli(
        data_path=args.data_path,
        agg_sample_size=args.agg_sample,
        dbscan_sample_size=args.dbscan_sample,
        silhouette_sample_size=args.sil_sample,
        random_state=args.seed,
    )


if __name__ == "__main__":
    main()