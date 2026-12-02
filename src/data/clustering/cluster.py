"""Compare and optimize three clustering algorithms on H2 booking features.

Run from project root:
    python -m src.clustering.cluster
    python -m src.clustering.cluster --sample-size 1500 --max-configs 4

All 3 algorithms are compared on the SAME representative random sample.
KMeans is ALSO fit to the full dataset after selection for usable segments.
Clustering never uses supervised targets to fit, tune, or score clusters.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline

from src.data.loader import load_data
from src.clustering.preprocessing import (
    SEED, FEATURES, build_clustering_preprocessor, make_clustering_table,
)

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "outputs" / "clustering"
ARTIFACTS_DIR = ROOT / "artifacts"


def fit_labels(algorithm: str, parameters: dict, X: np.ndarray, seed: int):
    """Fit clustering and return labels; no supervised outcome used."""
    if algorithm == "kmeans":
        model = KMeans(n_clusters=parameters["n_clusters"], n_init=10,
                       random_state=seed)
        return model, model.fit_predict(X)
    if algorithm == "agglomerative":
        model = AgglomerativeClustering(n_clusters=parameters["n_clusters"],
                                        linkage=parameters["linkage"])
        return model, model.fit_predict(X)
    if algorithm == "gmm":
        model = GaussianMixture(n_components=parameters["n_clusters"],
                                covariance_type=parameters["covariance_type"],
                                reg_covar=1e-5, n_init=1,
                                max_iter=150, random_state=seed)
        return model, model.fit_predict(X)
    raise ValueError(f"Unknown clustering algorithm: {algorithm}")


def unsupervised_metrics(X: np.ndarray, labels: np.ndarray, seed: int) -> dict:
    """Internal, unsupervised scores; silhouette uses <=800 sample points."""
    unique = np.unique(labels)
    if len(unique) < 2 or len(unique) >= len(X):
        return {"silhouette": float("-inf"),
                "davies_bouldin": float("inf"), "n_clusters_found": len(unique)}
    # Use the same reproducible subset size for each scored configuration.
    try:
        sil = float(silhouette_score(
            X, labels, sample_size=min(800, len(X)), random_state=seed,
        ))
    except ValueError:
        sil = float("-inf")
    db = float(davies_bouldin_score(X, labels))
    return {"silhouette": sil, "davies_bouldin": db,
            "n_clusters_found": len(unique)}


def candidates(algorithm: str) -> list[dict]:
    """Small systematic search, not labels/target-driven selection."""
    if algorithm == "kmeans":
        return [{"n_clusters": k} for k in range(2, 7)]
    if algorithm == "agglomerative":
        return [{"n_clusters": k, "linkage": method}
                for method in ("ward", "average") for k in range(2, 7)]
    if algorithm == "gmm":
        return [{"n_clusters": k, "covariance_type": cov}
                for cov in ("diag", "spherical") for k in range(2, 7)]
    raise ValueError(algorithm)


def save_profiles(X_raw: pd.DataFrame, labels: np.ndarray) -> None:
    """Descriptive cluster summary without using targets as clustering input."""
    summary = X_raw.copy()
    summary["cluster"] = labels
    counts = summary.groupby("cluster").size().rename("bookings")
    means = summary.groupby("cluster")[[
        "LeadTime", "TotalStayNights", "TotalGuests", "PreviousCancellations",
    ]].mean().add_prefix("mean_")
    cats = ["MarketSegment", "DepositType", "ReservedRoomType"]
    modes = summary.groupby("cluster")[cats].agg(
        lambda s: s.mode(dropna=True).iat[0] if not s.mode(dropna=True).empty
        else "Unknown"
    ).add_prefix("most_common_")
    profiles = pd.concat([counts, means, modes], axis=1)
    profiles["share"] = profiles["bookings"] / len(summary)
    profiles.to_csv(RESULTS_DIR / "cluster_profiles.csv")


def save_figures(X_sample: np.ndarray, labels_sample: np.ndarray,
                 seed: int, dendrogram_rows: int = 100) -> None:
    """Two-dimensional PCA plot is for VISUALIZATION, not model optimization."""
    coords = PCA(n_components=2, random_state=seed).fit_transform(X_sample)
    fig, ax = plt.subplots(figsize=(9, 6))
    scatter = ax.scatter(coords[:, 0], coords[:, 1], c=labels_sample,
                         cmap="tab10", s=9, alpha=0.65)
    ax.set(title="Full-data KMeans segments (PCA projection)",
           xlabel="PC 1", ylabel="PC 2")
    fig.colorbar(scatter, ax=ax, label="Cluster")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "clusters_pca.png", dpi=160)
    plt.close(fig)

    n = min(dendrogram_rows, len(X_sample))
    if n >= 3:
        indices = np.random.default_rng(seed).choice(len(X_sample), n, replace=False)
        tree = linkage(X_sample[indices], method="ward")
        fig, ax = plt.subplots(figsize=(11, 5))
        dendrogram(tree, ax=ax, truncate_mode="lastp", p=30)
        ax.set(title=f"Hierarchical dendrogram ({n} representative bookings)",
               ylabel="Euclidean linkage distance")
        fig.tight_layout()
        fig.savefig(RESULTS_DIR / "dendrogram.png", dpi=160)
        plt.close(fig)


def run(sample_size: int = 2500, max_configs: int = 10,
        seed: int = SEED) -> pd.DataFrame:
    if sample_size < 30 or max_configs < 1:
        raise ValueError("sample_size >= 30 and max_configs >= 1 required")
    X_raw = make_clustering_table(load_data()).reset_index(drop=True)
    preprocessor = build_clustering_preprocessor()
    # Allowed for unsupervised exploratory segmentation: no final labels used.
    X_full = np.asarray(preprocessor.fit_transform(X_raw), dtype="float32")
    if not np.isfinite(X_full).all():
        raise ValueError("Invalid transformed inputs: inspect cleaning/imputation")
    sample_n = min(sample_size, len(X_raw))
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(X_raw), size=sample_n, replace=False)
    X_sample = X_full[indices]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Rows: {len(X_raw):,} | encoded columns: {X_full.shape[1]} | "
          f"shared comparison sample: {sample_n:,}", flush=True)

    baselines = {
        "kmeans": {"n_clusters": 3},
        "agglomerative": {"n_clusters": 3, "linkage": "ward"},
        "gmm": {"n_clusters": 3, "covariance_type": "diag"},
    }
    rows, best_tuned = [], {}
    for name, baseline in baselines.items():
        print(f"\n=== {name} ===", flush=True)
        start = time.perf_counter()
        _, labels = fit_labels(name, baseline, X_sample, seed)
        metrics = unsupervised_metrics(X_sample, labels, seed)
        rows.append({"algorithm": name, "version": "baseline", **metrics,
                     "parameters": json.dumps(baseline, sort_keys=True),
                     "seconds": round(time.perf_counter()-start, 2)})
        print(f"baseline: {metrics}", flush=True)

        top = None
        for params in candidates(name)[:max_configs]:
            start = time.perf_counter()
            _, labels = fit_labels(name, params, X_sample, seed)
            metrics = unsupervised_metrics(X_sample, labels, seed)
            record = {"algorithm": name, "version": "tuned", **metrics,
                      "parameters": json.dumps(params, sort_keys=True),
                      "seconds": round(time.perf_counter()-start, 2)}
            # Higher Silhouette wins; lower DB breaks ties.
            if top is None or (record["silhouette"], -record["davies_bouldin"]) > (
                top["silhouette"], -top["davies_bouldin"]
            ):
                top = record
        if top is None or not np.isfinite(top["silhouette"]):
            raise RuntimeError(f"No valid {name} clustering in candidate configurations")
        rows.append(top)
        best_tuned[name] = json.loads(top["parameters"])
        print(f"tuned: silhouette={top['silhouette']:.4f} | {best_tuned[name]}",
              flush=True)

    comparison = pd.DataFrame(rows).sort_values(
        ["silhouette", "davies_bouldin"], ascending=[False, True]
    ).reset_index(drop=True)
    comparison.to_csv(RESULTS_DIR / "comparison.csv", index=False)

    # Full-data KMeans is deliberately fitted AFTER sample-based tuning.
    # Unlike Agglomerative, KMeans can also assign a segment to a new booking.
    best_k = int(best_tuned["kmeans"]["n_clusters"])
    final = Pipeline([
        ("preprocessor", build_clustering_preprocessor()),
        ("model", KMeans(n_clusters=best_k, n_init=10, random_state=seed)),
    ])
    print(f"\nFitting final KMeans (k={best_k}) on ALL {len(X_raw):,} rows...",
          flush=True)
    full_labels = final.fit_predict(X_raw)
    joblib.dump(final, ARTIFACTS_DIR / "clustering_kmeans_pipeline.joblib")
    pd.DataFrame({"source_row": np.arange(len(X_raw)),
                  "cluster": full_labels}).to_csv(
                      RESULTS_DIR / "full_kmeans_labels.csv", index=False
                  )
    save_profiles(X_raw, full_labels)
    save_figures(X_sample, full_labels[indices], seed)
    (RESULTS_DIR / "metadata.json").write_text(json.dumps({
        "seed": seed, "sample_size": sample_n, "total_records": len(X_raw),
        "comparison_basis": "identical random sample for all algorithms",
        "selection_metric": "maximum Silhouette; Davies-Bouldin tie-break",
        "tuned_parameters": best_tuned,
        "final_full_dataset_model": "kmeans",
        "input_columns": FEATURES,
        "note": "Unsupervised internal scores; no target labels used. "
                "PCA is for visualization only."
    }, indent=2), encoding="utf-8")
    return comparison


def main() -> None:
    parser = argparse.ArgumentParser(description="City Hotel unsupervised clustering")
    parser.add_argument("--sample-size", type=int, default=2500)
    parser.add_argument("--max-configs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    comparison = run(args.sample_size, args.max_configs, args.seed)
    print("\n", comparison.to_string(index=False))


if __name__ == "__main__":
    main()
