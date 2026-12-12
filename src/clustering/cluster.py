"""Task C: unsupervised clustering pipeline for City Hotel (H2).

Runs baseline vs. tuned K-Means, Agglomerative and DBSCAN, saves tables, plots
and segment profiles (ADR and cancellation are added strictly after fitting),
and stores reusable artifacts in artifacts/clustering_artifacts.joblib.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline

from src.clustering.preprocessing import (
    CATEGORICAL_FEATURES,
    MODEL_CATEGORICAL,
    MODEL_NUMERIC,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    ROOT_DIR,
    fit_transform_clustering_data,
    load_h2_cleaned,
    save_preprocessor,
)
from src.tuning.clustering.clustering import (
    AGGLOMERATIVE_BASELINE_PARAMS,
    DBSCAN_BASELINE_PARAMS,
    DEFAULT_AGG_SAMPLE_SIZE,
    DEFAULT_DBSCAN_SAMPLE_SIZE,
    DEFAULT_SILHOUETTE_SAMPLE_SIZE,
    KMEANS_BASELINE_PARAMS,
    OUTPUTS_DIR,
    evaluate_agglomerative,
    evaluate_dbscan,
    evaluate_kmeans,
    get_sample_indices,
    run_clustering_tuning,
    save_search_results,
)

ARTIFACTS_DIR = ROOT_DIR / "artifacts"
ARTIFACTS_PATH = ARTIFACTS_DIR / "clustering_artifacts.joblib"
PREPROCESSOR_PATH = ARTIFACTS_DIR / "clustering_preprocessor.joblib"

COMPARISON_COLUMNS = [
    "algorithm", "stage", "parameters", "n_samples_fitted", "n_clusters_found",
    "min_cluster_pct", "noise_pct", "silhouette", "davies_bouldin",
    "calinski_harabasz", "inertia", "runtime_sec",
]


def _mode(series: pd.Series) -> str:
    modes = series.dropna().mode()
    return str(modes.iloc[0]) if not modes.empty else "Unknown"


def _describe_segment(row: pd.Series, lead_median: float) -> tuple[str, str]:
    """Plain-English label and description built from the profile values."""
    lead = row["median_LeadTime"]
    kids_pct = 100 * row["mean_HasChildren"]
    guests = row["mean_TotalGuests"]
    nights = row["mean_TotalNights"]

    if lead >= lead_median * 1.25:
        timing = "Advance-planned"
    elif lead <= lead_median * 0.6:
        timing = "Short-notice"
    else:
        timing = "Mid-lead"

    if kids_pct >= 50:
        party = "family"
    elif guests <= 1.5:
        party = "solo/small-party"
    else:
        party = "adult couple/group"

    label = f"{timing} {party} bookings ({row['mode_MarketSegment']})"
    description = (
        f"median lead {lead:.0f} days, {nights:.1f} nights, {guests:.2f} guests, "
        f"{kids_pct:.0f}% with children, {row['mean_TotalOfSpecialRequests']:.2f} "
        f"special requests, mostly {row['mode_CustomerType']} / {row['mode_DepositType']}."
    )
    return label, description


def build_cluster_profiles(
    df_full: pd.DataFrame, X_df: pd.DataFrame, labels: np.ndarray
) -> tuple[pd.DataFrame, dict[int, str]]:
    """Mean/median/mode per cluster, plus post-hoc ADR and cancellation rate."""
    prof = X_df.copy()
    prof["TotalNights"] = prof["StaysInWeekendNights"].fillna(0) + prof["StaysInWeekNights"].fillna(0)
    kids = prof["Children"].fillna(0) + prof["Babies"].fillna(0)
    prof["TotalGuests"] = prof["Adults"].fillna(0) + kids
    prof["HasChildren"] = (kids > 0).astype(float)
    prof["cluster"] = np.asarray(labels, dtype=int)

    numeric = NUMERIC_FEATURES + ["TotalNights", "TotalGuests", "HasChildren"]
    grouped = prof.groupby("cluster", sort=True)
    counts = grouped.size().rename("booking_count")
    parts = [
        counts,
        (100 * counts / len(prof)).round(2).rename("share_pct"),
        grouped[numeric].mean().round(3).add_prefix("mean_"),
        grouped[numeric].median().round(3).add_prefix("median_"),
        grouped[CATEGORICAL_FEATURES].agg(_mode).add_prefix("mode_"),
    ]
    # Post-hoc description only: never used for fitting or selection.
    for column, name, scale in [("ADR", "posthoc_avg_adr", 1),
                                ("IsCanceled", "posthoc_cancellation_rate_pct", 100)]:
        if column in df_full.columns:
            values = pd.to_numeric(df_full[column], errors="coerce").to_numpy()
            means = pd.Series(values, index=prof.index).groupby(prof["cluster"]).mean()
            parts.append((means * scale).round(2).rename(name))

    profiles = pd.concat(parts, axis=1).reset_index()
    lead_median = float(prof["LeadTime"].median())
    described = [_describe_segment(row, lead_median) for _, row in profiles.iterrows()]
    profiles.insert(3, "segment_label", [d[0] for d in described])
    profiles["segment_description"] = [d[1] for d in described]
    summaries = {int(c): f"{label}: {desc}"
                 for c, (label, desc) in zip(profiles["cluster"], described)}
    return profiles, summaries


def plot_kmeans_elbow_silhouette(trials: pd.DataFrame, selected_k: int, path: Path) -> None:
    ks = trials["n_clusters_param"].astype(int)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, column, title in zip(axes, ["inertia", "silhouette"],
                                 ["Elbow Curve (Inertia)", "Silhouette Score"]):
        ax.plot(ks, trials[column], marker="o", linewidth=2)
        ax.axvline(selected_k, color="red", linestyle="--", label=f"Selected k={selected_k}")
        ax.set(title=f"K-Means {title}", xlabel="Number of clusters (k)", ylabel=column)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_dendrogram(X_sample: np.ndarray, method: str, path: Path, p: int = 30) -> None:
    """Truncated dendrogram using the tuned linkage method."""
    fig, ax = plt.subplots(figsize=(12, 5.2))
    dendrogram(linkage(X_sample, method=method), ax=ax, truncate_mode="lastp", p=p,
               leaf_rotation=90, leaf_font_size=8, show_contracted=True)
    ax.set(title=f"{method.title()}-linkage dendrogram (last {p} merges, n={len(X_sample):,})",
           xlabel="Cluster size / sample index", ylabel=f"{method.title()} linkage distance")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_clusters_pca_2d(X: np.ndarray, labels: np.ndarray, path: Path,
                         random_state: int = RANDOM_STATE) -> PCA:
    pca = PCA(n_components=2, random_state=random_state)
    coords = pca.fit_transform(X)
    variance = 100 * pca.explained_variance_ratio_
    idx = get_sample_indices(len(X), 10000, random_state)
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    for cid in np.unique(labels):
        mask = idx[labels[idx] == cid]
        ax.scatter(coords[mask, 0], coords[mask, 1], s=10, alpha=0.5,
                   label=f"Cluster {cid} (n={(labels == cid).sum():,})")
    ax.set(title=f"Final K-Means clusters in PCA space ({len(idx):,} points shown)",
           xlabel=f"PC1 ({variance[0]:.1f}% variance)",
           ylabel=f"PC2 ({variance[1]:.1f}% variance)")
    ax.legend(markerscale=2)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return pca


def print_clustering_report(comparison: pd.DataFrame, profiles: pd.DataFrame,
                            summaries: dict[int, str]) -> None:
    print("\n=== Baseline vs. Tuned Clustering Metrics ===")
    columns = ["algorithm", "stage", "parameters", "n_clusters_found", "min_cluster_pct",
               "noise_pct", "silhouette", "davies_bouldin", "calinski_harabasz"]
    print(comparison[columns].to_string(index=False))
    print("\n=== K-Means Customer Segments ===")
    for _, row in profiles.iterrows():
        cid = int(row["cluster"])
        extra = []
        if "posthoc_avg_adr" in profiles.columns:
            extra.append(f"avg ADR={row['posthoc_avg_adr']:.2f}")
        if "posthoc_cancellation_rate_pct" in profiles.columns:
            extra.append(f"cancel rate={row['posthoc_cancellation_rate_pct']:.1f}%")
        print(f"Cluster {cid} ({int(row['booking_count']):,}, {row['share_pct']:.1f}%): "
              f"{summaries[cid]} [post-hoc: {', '.join(extra)}]")


def run_clustering_pipeline(
    data_path: Path | str | None = None,
    agg_sample_size: int = DEFAULT_AGG_SAMPLE_SIZE,
    dbscan_sample_size: int = DEFAULT_DBSCAN_SAMPLE_SIZE,
    silhouette_sample_size: int = DEFAULT_SILHOUETTE_SAMPLE_SIZE,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Baseline, tuning, profiling, plots and artifacts."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_h2_cleaned(data_path)
    X, preprocessor, feature_names, X_df = fit_transform_clustering_data(df)
    print(f"Loaded H2: {len(df):,} rows | encoded features: {X.shape[1]}", flush=True)

    tuning = run_clustering_tuning(
        X, agg_sample_size, dbscan_sample_size, silhouette_sample_size, random_state)
    save_search_results(tuning)
    X_agg = X[tuning["agg_indices"]]
    X_db = X[tuning["dbscan_indices"]]

    print("[Baseline] Running the three baseline configurations...", flush=True)
    args = (silhouette_sample_size, random_state)
    baselines = {
        "kmeans": evaluate_kmeans(X, KMEANS_BASELINE_PARAMS, *args)[2],
        "agglomerative": evaluate_agglomerative(X_agg, AGGLOMERATIVE_BASELINE_PARAMS, *args)[2],
        "dbscan": evaluate_dbscan(X_db, DBSCAN_BASELINE_PARAMS, *args)[2],
    }
    comparison = pd.DataFrame([
        {"stage": stage, **records[name]}
        for name in baselines
        for stage, records in [("baseline", baselines), ("tuned", tuning["best_records"])]
    ])[COMPARISON_COLUMNS]
    comparison.to_csv(OUTPUTS_DIR / "clustering_baseline_vs_tuned.csv", index=False)

    model = tuning["best_kmeans_model"]
    labels = tuning["best_kmeans_labels"]
    selected_k = int(tuning["best_records"]["kmeans"]["n_clusters_param"])
    profiles, summaries = build_cluster_profiles(df, X_df, labels)
    profiles.to_csv(OUTPUTS_DIR / "cluster_profiles.csv", index=False)

    plot_kmeans_elbow_silhouette(tuning["kmeans_trials_df"], selected_k,
                                 OUTPUTS_DIR / "kmeans_elbow_silhouette.png")
    method = tuning["best_records"]["agglomerative"]["linkage"]
    plot_dendrogram(X_agg, method, OUTPUTS_DIR / "dendrogram.png")
    pca = plot_clusters_pca_2d(X, labels, OUTPUTS_DIR / "clusters_pca_2d.png", random_state)

    save_preprocessor(preprocessor, PREPROCESSOR_PATH)
    artifacts = {
        "pipeline": Pipeline([("preprocessor", preprocessor), ("kmeans", model)]),
        "preprocessor": preprocessor,
        "kmeans_model": model,
        "pca_2d": pca,
        "numeric_features": MODEL_NUMERIC,
        "categorical_features": MODEL_CATEGORICAL,
        "feature_names": feature_names,
        "selected_k": selected_k,
        "tuned_params": {name: json.loads(rec["parameters"])
                         for name, rec in tuning["best_records"].items()},
        "baseline_vs_tuned": comparison,
        "cluster_profiles": profiles,
        "segment_summaries": summaries,
        "random_state": random_state,
        "sampling": {"kmeans": len(X), "agglomerative": len(X_agg),
                     "dbscan": len(X_db), "silhouette": silhouette_sample_size},
        "posthoc_note": "ADR and IsCanceled were used only to describe finished clusters.",
    }
    joblib.dump(artifacts, ARTIFACTS_PATH)
    print_clustering_report(comparison, profiles, summaries)
    print(f"\nSaved artifacts to: {ARTIFACTS_PATH}\nSaved outputs to:   {OUTPUTS_DIR}")
    return artifacts


def evaluate_clustering_artifacts(
    artifact_path: Path | str = ARTIFACTS_PATH,
    data_path: Path | str | None = None,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Print the saved report, running the pipeline first if needed."""
    path = Path(artifact_path)
    if not path.exists():
        print(f"Artifact '{path}' not found. Running the clustering pipeline first...")
        return run_clustering_pipeline(data_path=data_path, random_state=random_state)
    artifacts = joblib.load(path)
    print_clustering_report(artifacts["baseline_vs_tuned"], artifacts["cluster_profiles"],
                            artifacts["segment_summaries"])
    return artifacts


def main() -> None:
    parser = argparse.ArgumentParser(description="City Hotel clustering pipeline")
    parser.add_argument("--data-path", type=str, default=None)
    parser.add_argument("--agg-sample", type=int, default=DEFAULT_AGG_SAMPLE_SIZE)
    parser.add_argument("--dbscan-sample", type=int, default=DEFAULT_DBSCAN_SAMPLE_SIZE)
    parser.add_argument("--sil-sample", type=int, default=DEFAULT_SILHOUETTE_SAMPLE_SIZE)
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    a = parser.parse_args()
    run_clustering_pipeline(a.data_path, a.agg_sample, a.dbscan_sample, a.sil_sample, a.seed)


if __name__ == "__main__":
    main()