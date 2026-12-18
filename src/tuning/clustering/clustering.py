"""Parameter search for City Hotel (H2) clustering using internal metrics only.

Selection rule (applied to every algorithm): among configurations where every
cluster holds at least MIN_CLUSTER_PCT of points, noise is at most
MAX_NOISE_PCT and the cluster count is in range, rank the candidates on Silhouette, Davies-Bouldin and Calinski-Harabasz and
take the lowest rank-sum (ties go to the higher Silhouette).
K-Means additionally requires 3-6 clusters so the segments are usable.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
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

MIN_CLUSTER_PCT = 5.0
MAX_NOISE_PCT = 20.0
KMEANS_K_RANGE = (3, 6)

KMEANS_BASELINE_PARAMS = {"n_clusters": 3, "init": "k-means++", "n_init": 10}
AGGLOMERATIVE_BASELINE_PARAMS = {"n_clusters": 3, "linkage": "ward"}
DBSCAN_BASELINE_PARAMS = {"eps": 1.5, "min_samples": 10}

KMEANS_K_GRID = [2, 3, 4, 5, 6, 7, 8]
AGGLOMERATIVE_K_GRID = [2, 3, 4, 5, 6]
AGGLOMERATIVE_LINKAGE_GRID = ["ward", "complete", "average"]
DBSCAN_EPS_GRID = [0.8, 1.2, 1.5, 2.0, 2.5]
DBSCAN_MIN_SAMPLES_GRID = [10, 20, 50]


def get_sample_indices(n_rows: int, sample_size: int,
                       random_state: int = RANDOM_STATE) -> np.ndarray:
    """Reproducible random row indices without replacement."""
    rng = np.random.default_rng(random_state)
    return rng.choice(n_rows, size=min(int(sample_size), int(n_rows)), replace=False)


def compute_internal_metrics(
    X: np.ndarray,
    labels: np.ndarray,
    silhouette_sample_size: int = DEFAULT_SILHOUETTE_SAMPLE_SIZE,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Internal metrics on non-noise points (label -1 is DBSCAN noise)."""
    labels = np.asarray(labels)
    keep = labels != -1
    X_eval, y = X[keep], labels[keep]
    _, counts = np.unique(y, return_counts=True)
    k = len(counts)
    result = {
        "n_clusters_found": int(k),
        "noise_pct": round(float(100 * (~keep).mean()), 2),
        "min_cluster_pct": round(float(100 * counts.min() / len(labels)), 2) if k else 0.0,
        "silhouette": np.nan,
        "davies_bouldin": np.nan,
        "calinski_harabasz": np.nan,
        "valid": False,
    }
    if k < 2 or len(y) <= k:
        return result
    n = min(int(silhouette_sample_size), len(y))
    result.update(
        silhouette=round(float(silhouette_score(
            X_eval, y, sample_size=n if n < len(y) else None,
            random_state=random_state)), 4),
        davies_bouldin=round(float(davies_bouldin_score(X_eval, y)), 4),
        calinski_harabasz=round(float(calinski_harabasz_score(X_eval, y)), 2),
        valid=True,
    )
    return result


def _fit_and_score(algorithm, model, X, params, silhouette_sample_size, random_state):
    start = time.perf_counter()
    labels = model.fit_predict(X)
    metrics = compute_internal_metrics(X, labels, silhouette_sample_size, random_state)
    record = {
        "algorithm": algorithm,
        "parameters": json.dumps(params, sort_keys=True),
        "n_clusters_param": params.get("n_clusters"),
        "linkage": params.get("linkage"),
        "eps": params.get("eps"),
        "min_samples": params.get("min_samples"),
        "n_samples_fitted": int(len(X)),
        "inertia": round(float(model.inertia_), 2) if hasattr(model, "inertia_") else np.nan,
        "runtime_sec": round(time.perf_counter() - start, 3),
        **metrics,
    }
    return model, labels, record


def evaluate_kmeans(X, params, silhouette_sample_size=DEFAULT_SILHOUETTE_SAMPLE_SIZE,
                    random_state=RANDOM_STATE):
    model = KMeans(n_clusters=params["n_clusters"], init=params.get("init", "k-means++"),
                   n_init=params.get("n_init", 10), random_state=random_state)
    return _fit_and_score("kmeans", model, X, params, silhouette_sample_size, random_state)


def evaluate_agglomerative(X, params, silhouette_sample_size=DEFAULT_SILHOUETTE_SAMPLE_SIZE,
                           random_state=RANDOM_STATE):
    model = AgglomerativeClustering(n_clusters=params["n_clusters"], linkage=params["linkage"])
    return _fit_and_score("agglomerative", model, X, params, silhouette_sample_size, random_state)


def evaluate_dbscan(X, params, silhouette_sample_size=DEFAULT_SILHOUETTE_SAMPLE_SIZE,
                    random_state=RANDOM_STATE):
    model = DBSCAN(eps=params["eps"], min_samples=params["min_samples"], n_jobs=-1)
    return _fit_and_score("dbscan", model, X, params, silhouette_sample_size, random_state)


def _ranks(values: list[float], higher_is_better: bool) -> list[int]:
    """1 = best. Ties share the better rank."""
    order = sorted(values, reverse=higher_is_better)
    return [order.index(v) + 1 for v in values]


def select_best_record(records: list[dict[str, Any]], min_k: int = 2,
                       max_k: int = 10) -> dict[str, Any]:
    """Apply the selection rule described in the module docstring."""
    valid = [r for r in records if r["valid"]]
    if not valid:
        raise RuntimeError("No configuration produced at least two clusters.")
    eligible = [
        r for r in valid
        if r["min_cluster_pct"] >= MIN_CLUSTER_PCT
        and r["noise_pct"] <= MAX_NOISE_PCT
        and min_k <= r["n_clusters_found"] <= max_k
    ]
    if not eligible:
        print(f"[Warning] No {records[0]['algorithm']} trial met the size/noise rule; "
              "using the best silhouette. Inspect these clusters before reporting them.")
    pool = eligible or valid
    # Rank every candidate on all three internal metrics; lowest rank-sum wins.
    sil = _ranks([r["silhouette"] for r in pool], higher_is_better=True)
    dbi = _ranks([r["davies_bouldin"] for r in pool], higher_is_better=False)
    chi = _ranks([r["calinski_harabasz"] for r in pool], higher_is_better=True)
    totals = [a + b + c for a, b, c in zip(sil, dbi, chi)]
    best = min(zip(totals, [-r["silhouette"] for r in pool], range(len(pool))))
    best = pool[best[2]]
    best["met_selection_rule"] = bool(eligible)
    return best


def run_clustering_tuning(
    X_full: np.ndarray,
    agg_sample_size: int = DEFAULT_AGG_SAMPLE_SIZE,
    dbscan_sample_size: int = DEFAULT_DBSCAN_SAMPLE_SIZE,
    silhouette_sample_size: int = DEFAULT_SILHOUETTE_SAMPLE_SIZE,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Tune all three algorithms and return every trial plus the winners."""
    agg_indices = get_sample_indices(len(X_full), agg_sample_size, random_state)
    db_indices = get_sample_indices(len(X_full), dbscan_sample_size, random_state)
    X_agg, X_db = X_full[agg_indices], X_full[db_indices]
    args = (silhouette_sample_size, random_state)

    print(f"[Tuning] K-Means (full n={len(X_full):,}, k={KMEANS_K_GRID})...", flush=True)
    km = {k: evaluate_kmeans(X_full, {**KMEANS_BASELINE_PARAMS, "n_clusters": k}, *args)
          for k in KMEANS_K_GRID}
    km_records = [v[2] for v in km.values()]
    best_km = select_best_record(km_records, *KMEANS_K_RANGE)
    best_model, best_labels, _ = km[best_km["n_clusters_param"]]

    print(f"[Tuning] Agglomerative (sample n={len(X_agg):,})...", flush=True)
    agg_records = [
        evaluate_agglomerative(X_agg, {"n_clusters": k, "linkage": method}, *args)[2]
        for method in AGGLOMERATIVE_LINKAGE_GRID for k in AGGLOMERATIVE_K_GRID
    ]

    print(f"[Tuning] DBSCAN (sample n={len(X_db):,})...", flush=True)
    db_records = [
        evaluate_dbscan(X_db, {"eps": eps, "min_samples": ms}, *args)[2]
        for eps in DBSCAN_EPS_GRID for ms in DBSCAN_MIN_SAMPLES_GRID
    ]

    best_records = {
        "kmeans": best_km,
        "agglomerative": select_best_record(agg_records),
        "dbscan": select_best_record(db_records),
    }
    return {
        "trials_df": pd.DataFrame(km_records + agg_records + db_records),
        "kmeans_trials_df": pd.DataFrame(km_records),
        "best_records": best_records,
        "best_kmeans_model": best_model,
        "best_kmeans_labels": best_labels,
        "agg_indices": agg_indices,
        "dbscan_indices": db_indices,
    }


def save_search_results(results: dict[str, Any]) -> None:
    """Write all trials and the winning parameters."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    results["trials_df"].to_csv(OUTPUTS_DIR / "clustering_search_trials.csv", index=False)
    best = {name: json.loads(rec["parameters"])
            for name, rec in results["best_records"].items()}
    (OUTPUTS_DIR / "best_clustering_params.json").write_text(
        json.dumps(best, indent=2), encoding="utf-8")


def run_tuning_cli(
    data_path: Path | str | None = None,
    agg_sample_size: int = DEFAULT_AGG_SAMPLE_SIZE,
    dbscan_sample_size: int = DEFAULT_DBSCAN_SAMPLE_SIZE,
    silhouette_sample_size: int = DEFAULT_SILHOUETTE_SAMPLE_SIZE,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Entry point for `python main.py tune --task clustering`."""
    X_full = fit_transform_clustering_data(load_h2_cleaned(data_path))[0]
    results = run_clustering_tuning(
        X_full, agg_sample_size, dbscan_sample_size, silhouette_sample_size, random_state)
    save_search_results(results)
    columns = ["algorithm", "parameters", "n_clusters_found", "min_cluster_pct",
               "noise_pct", "silhouette", "davies_bouldin", "calinski_harabasz"]
    print("\nBest tuned configurations:")
    print(pd.DataFrame(results["best_records"].values())[columns].to_string(index=False))
    print(f"\nSaved search results to: {OUTPUTS_DIR}")
    return results["trials_df"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune City Hotel clustering")
    parser.add_argument("--data-path", type=str, default=None)
    parser.add_argument("--agg-sample", type=int, default=DEFAULT_AGG_SAMPLE_SIZE)
    parser.add_argument("--dbscan-sample", type=int, default=DEFAULT_DBSCAN_SAMPLE_SIZE)
    parser.add_argument("--sil-sample", type=int, default=DEFAULT_SILHOUETTE_SAMPLE_SIZE)
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    a = parser.parse_args()
    run_tuning_cli(a.data_path, a.agg_sample, a.dbscan_sample, a.sil_sample, a.seed)


if __name__ == "__main__":
    main()