"""Task C: End-to-end unsupervised clustering pipeline for City Hotel (H2).

Runs baseline vs. tuned comparisons for K-Means, Agglomerative Clustering, and
DBSCAN, generates diagnostic and cluster visualizations, produces business
segment profiles (with strictly post-hoc descriptive ADR/cancellation checks),
and saves reusable artifacts to artifacts/clustering_artifacts.joblib.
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

from src.clustering.preprocessing import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    ROOT_DIR,
    fit_transform_clustering_data,
    load_h2_cleaned,
)
from src.tuning.clustering.clustering import (
    AGGLOMERATIVE_BASELINE_PARAMS,
    DBSCAN_BASELINE_PARAMS,
    DEFAULT_AGG_SAMPLE_SIZE,
    DEFAULT_DBSCAN_SAMPLE_SIZE,
    DEFAULT_SILHOUETTE_SAMPLE_SIZE,
    KMEANS_BASELINE_PARAMS,
    evaluate_agglomerative,
    evaluate_dbscan,
    evaluate_kmeans,
    get_sample_indices,
    run_clustering_tuning,
)

OUTPUTS_DIR = ROOT_DIR / "outputs" / "clustering"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
ARTIFACTS_PATH = ARTIFACTS_DIR / "clustering_artifacts.joblib"

COMPARISON_COLUMNS: list[str] = [
    "algorithm",
    "stage",
    "parameters",
    "n_samples_fitted",
    "n_clusters_found",
    "noise_pct",
    "silhouette",
    "davies_bouldin",
    "calinski_harabasz",
    "inertia",
    "runtime_sec",
]


def _safe_mode(series: pd.Series) -> str:
    modes = series.dropna().mode()
    return str(modes.iloc[0]) if not modes.empty else "Unknown"


def _describe_segment(
    row: pd.Series,
    global_lead_median: float,
    global_nights_mean: float,
    global_guests_mean: float,
    global_requests_mean: float,
) -> tuple[str, str]:
    """Generate a deterministic, plain-English label and description per cluster."""
    lead = float(row["median_LeadTime"])
    nights = float(row["mean_TotalNights"])
    guests = float(row["mean_TotalGuests"])
    repeat_pct = float(row["mean_IsRepeatedGuest"]) * 100.0
    prev_cancel = float(row["mean_PreviousCancellations"])
    parking_pct = float(row["mean_RequiredCarParkingSpaces"]) * 100.0
    requests = float(row["mean_TotalOfSpecialRequests"])
    segment = str(row["mode_MarketSegment"])
    deposit = str(row["mode_DepositType"])
    customer = str(row["mode_CustomerType"])
    meal = str(row["mode_Meal"])

    if lead >= global_lead_median * 1.5:
        lead_phrase = "Advance-planned"
    elif lead <= global_lead_median * 0.5:
        lead_phrase = "Short-lead"
    else:
        lead_phrase = "Mid-lead"

    if guests >= max(2.4, global_guests_mean * 1.25):
        party_phrase = "family/multi-guest"
    elif guests <= 1.3:
        party_phrase = "solo"
    else:
        party_phrase = "couple/pair"

    if nights >= max(4.0, global_nights_mean * 1.35):
        stay_phrase = "extended-stay"
    elif nights <= 2.2:
        stay_phrase = "short-stay"
    else:
        stay_phrase = "standard-stay"

    traits: list[str] = []
    if deposit != "No Deposit":
        traits.append(f"{deposit} deposit")
    if repeat_pct >= 15.0:
        traits.append(f"high repeat-guest share ({repeat_pct:.1f}%)")
    if prev_cancel >= 0.5:
        traits.append(f"elevated prior cancellations (avg {prev_cancel:.2f})")
    if requests >= max(1.0, global_requests_mean * 1.5):
        traits.append(f"frequent special requests (avg {requests:.2f})")
    if parking_pct >= 15.0:
        traits.append(f"notable parking demand ({parking_pct:.1f}%)")

    label = f"{lead_phrase} {stay_phrase} {party_phrase} ({segment})"
    trait_text = f" Notable traits: {', '.join(traits)}." if traits else ""
    description = (
        f"{lead_phrase} {party_phrase} bookings averaging {nights:.1f} nights "
        f"(median lead time {lead:.0f} days, avg {guests:.2f} guests), "
        f"primarily {segment} / {customer} with {deposit} terms and {meal} meal plan."
        f"{trait_text}"
    )
    return label, description


def build_cluster_profiles(
    df_full: pd.DataFrame,
    X_features_df: pd.DataFrame,
    labels: np.ndarray,
) -> tuple[pd.DataFrame, dict[int, str]]:
    """Build cluster summary profiles with post-hoc descriptive ADR/cancellation."""
    prof = X_features_df.copy()
    prof["TotalNights"] = (
        prof["StaysInWeekendNights"].fillna(0) + prof["StaysInWeekNights"].fillna(0)
    )
    prof["TotalGuests"] = (
        prof["Adults"].fillna(0)
        + prof["Children"].fillna(0)
        + prof["Babies"].fillna(0)
    )
    prof["cluster"] = np.asarray(labels, dtype=int)

    profile_numeric = NUMERIC_FEATURES + ["TotalNights", "TotalGuests"]
    grouped = prof.groupby("cluster", sort=True)

    counts = grouped.size().rename("booking_count")
    shares = (counts / len(prof) * 100.0).round(2).rename("share_pct")
    means = grouped[profile_numeric].mean().round(3).add_prefix("mean_")
    medians = grouped[profile_numeric].median().round(3).add_prefix("median_")
    modes = grouped[CATEGORICAL_FEATURES].agg(_safe_mode).add_prefix("mode_")

    parts: list[pd.Series | pd.DataFrame] = [counts, shares, means, medians, modes]

    # Strictly post-hoc descriptive enrichment: never used during clustering or tuning.
    posthoc = pd.DataFrame({"cluster": prof["cluster"]})
    if "ADR" in df_full.columns:
        posthoc["ADR"] = pd.to_numeric(df_full["ADR"], errors="coerce")
        parts.append(
            posthoc.groupby("cluster")["ADR"]
            .mean()
            .round(2)
            .rename("posthoc_avg_adr")
        )
    if "IsCanceled" in df_full.columns:
        posthoc["IsCanceled"] = pd.to_numeric(df_full["IsCanceled"], errors="coerce")
        parts.append(
            (posthoc.groupby("cluster")["IsCanceled"].mean() * 100.0)
            .round(2)
            .rename("posthoc_cancellation_rate_pct")
        )

    profiles_df = pd.concat(parts, axis=1).reset_index()

    global_lead_median = float(prof["LeadTime"].median())
    global_nights_mean = float(prof["TotalNights"].mean())
    global_guests_mean = float(prof["TotalGuests"].mean())
    global_requests_mean = float(prof["TotalOfSpecialRequests"].mean())

    labels_list: list[str] = []
    desc_list: list[str] = []
    summaries: dict[int, str] = {}

    for _, row in profiles_df.iterrows():
        cid = int(row["cluster"])
        seg_label, seg_desc = _describe_segment(
            row,
            global_lead_median=global_lead_median,
            global_nights_mean=global_nights_mean,
            global_guests_mean=global_guests_mean,
            global_requests_mean=global_requests_mean,
        )
        labels_list.append(seg_label)
        desc_list.append(seg_desc)
        summaries[cid] = f"{seg_label}: {seg_desc}"

    profiles_df.insert(3, "segment_label", labels_list)
    profiles_df["segment_description"] = desc_list
    return profiles_df, summaries


def plot_kmeans_elbow_silhouette(
    kmeans_trials_df: pd.DataFrame,
    selected_k: int,
    output_path: Path,
) -> None:
    """Save dual-panel K-Means Inertia Elbow and Silhouette plot."""
    df_plot = kmeans_trials_df.sort_values("n_clusters_param")
    ks = df_plot["n_clusters_param"].astype(int).to_numpy()
    inertias = df_plot["inertia"].to_numpy()
    silhouettes = df_plot["silhouette"].to_numpy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

    ax1.plot(ks, inertias, marker="o", linewidth=2, color="#1f77b4")
    ax1.axvline(selected_k, color="#d62728", linestyle="--", label=f"Selected k={selected_k}")
    ax1.set_title("K-Means Elbow Curve (Full H2 Dataset)")
    ax1.set_xlabel("Number of Clusters (k)")
    ax1.set_ylabel("Inertia (Within-Cluster SSE)")
    ax1.set_xticks(ks)
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(ks, silhouettes, marker="s", linewidth=2, color="#2ca02c")
    ax2.axvline(selected_k, color="#d62728", linestyle="--", label=f"Selected k={selected_k}")
    best_sil = float(
        df_plot.loc[df_plot["n_clusters_param"] == selected_k, "silhouette"].iloc[0]
    )
    ax2.scatter([selected_k], [best_sil], color="#d62728", s=70, zorder=5)
    ax2.set_title("K-Means Silhouette Score Across k")
    ax2.set_xlabel("Number of Clusters (k)")
    ax2.set_ylabel("Silhouette Score")
    ax2.set_xticks(ks)
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_agglomerative_dendrogram(
    X_agg_sample: np.ndarray,
    output_path: Path,
    p: int = 30,
) -> None:
    """Save truncated Ward hierarchical clustering dendrogram on the sample."""
    Z = linkage(X_agg_sample, method="ward")
    fig, ax = plt.subplots(figsize=(12, 5.2))
    dendrogram(
        Z,
        ax=ax,
        truncate_mode="lastp",
        p=p,
        leaf_rotation=90.0,
        leaf_font_size=8.0,
        show_contracted=True,
    )
    ax.set_title(
        f"Agglomerative Ward Dendrogram (Truncated last {p} merges, n={len(X_agg_sample):,})"
    )
    ax.set_xlabel("Cluster Size / Sample Index")
    ax.set_ylabel("Ward Linkage Distance")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_clusters_pca_2d(
    X_full: np.ndarray,
    labels: np.ndarray,
    output_path: Path,
    plot_sample_size: int = 10000,
    random_state: int = RANDOM_STATE,
) -> PCA:
    """Fit 2D PCA on full standardized features and scatter-plot final clusters."""
    pca = PCA(n_components=2, random_state=random_state)
    coords_full = pca.fit_transform(X_full)
    var_ratio = pca.explained_variance_ratio_ * 100.0

    plot_idx = get_sample_indices(len(X_full), plot_sample_size, random_state)
    coords = coords_full[plot_idx]
    plot_labels = np.asarray(labels)[plot_idx]

    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    unique_clusters = np.unique(plot_labels)
    cmap = plt.get_cmap("tab10")

    for i, cid in enumerate(unique_clusters):
        mask = plot_labels == cid
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=10,
            alpha=0.55,
            color=cmap(i % 10),
            label=f"Cluster {cid} (n={(labels == cid).sum():,})",
        )

    ax.set_title(
        f"Final K-Means Clusters in 2D PCA Space (plotted n={len(plot_idx):,} of {len(X_full):,})"
    )
    ax.set_xlabel(f"PC1 ({var_ratio[0]:.1f}% variance explained)")
    ax.set_ylabel(f"PC2 ({var_ratio[1]:.1f}% variance explained)")
    ax.grid(True, alpha=0.25)
    ax.legend(markerscale=2.0, frameon=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return pca


def run_clustering_pipeline(
    data_path: Path | str | None = None,
    agg_sample_size: int = DEFAULT_AGG_SAMPLE_SIZE,
    dbscan_sample_size: int = DEFAULT_DBSCAN_SAMPLE_SIZE,
    silhouette_sample_size: int = DEFAULT_SILHOUETTE_SAMPLE_SIZE,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Execute full Task C workflow: baseline, tuning, profiling, plots, and artifacts."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    df_full = load_h2_cleaned(data_path)
    X_full, preprocessor, feature_names, X_features_df = fit_transform_clustering_data(
        df_full
    )

    agg_indices = get_sample_indices(len(X_full), agg_sample_size, random_state)
    dbscan_indices = get_sample_indices(len(X_full), dbscan_sample_size, random_state)
    X_agg = X_full[agg_indices]
    X_dbscan = X_full[dbscan_indices]

    print(
        f"Loaded H2 dataset: {len(df_full):,} rows | "
        f"Clustering features: {len(X_features_df.columns)} raw -> {X_full.shape[1]} encoded",
        flush=True,
    )

    print("[Baseline] Running K-Means, Agglomerative, and DBSCAN baselines...", flush=True)
    _, _, km_base_rec = evaluate_kmeans(
        X_full,
        KMEANS_BASELINE_PARAMS,
        silhouette_sample_size=silhouette_sample_size,
        random_state=random_state,
    )
    _, _, agg_base_rec = evaluate_agglomerative(
        X_agg,
        AGGLOMERATIVE_BASELINE_PARAMS,
        silhouette_sample_size=silhouette_sample_size,
        random_state=random_state,
    )
    _, _, db_base_rec = evaluate_dbscan(
        X_dbscan,
        DBSCAN_BASELINE_PARAMS,
        silhouette_sample_size=silhouette_sample_size,
        random_state=random_state,
    )

    tuning = run_clustering_tuning(
        X_full,
        agg_sample_size=agg_sample_size,
        dbscan_sample_size=dbscan_sample_size,
        silhouette_sample_size=silhouette_sample_size,
        random_state=random_state,
        agg_indices=agg_indices,
        dbscan_indices=dbscan_indices,
    )

    comparison_rows = [
        {"stage": "baseline", **km_base_rec},
        {"stage": "tuned", **tuning["best_records"]["kmeans"]},
        {"stage": "baseline", **agg_base_rec},
        {"stage": "tuned", **tuning["best_records"]["agglomerative"]},
        {"stage": "baseline", **db_base_rec},
        {"stage": "tuned", **tuning["best_records"]["dbscan"]},
    ]
    baseline_vs_tuned_df = pd.DataFrame(comparison_rows)[COMPARISON_COLUMNS]
    trials_df = tuning["trials_df"]

    baseline_vs_tuned_path = OUTPUTS_DIR / "clustering_baseline_vs_tuned.csv"
    trials_path = OUTPUTS_DIR / "clustering_search_trials.csv"
    baseline_vs_tuned_df.to_csv(baseline_vs_tuned_path, index=False)
    trials_df.to_csv(trials_path, index=False)

    final_kmeans_model = tuning["best_kmeans_model"]
    final_labels = tuning["best_kmeans_labels"]
    selected_k = int(tuning["best_records"]["kmeans"]["n_clusters_param"])

    profiles_df, segment_summaries = build_cluster_profiles(
        df_full, X_features_df, final_labels
    )
    profiles_path = OUTPUTS_DIR / "cluster_profiles.csv"
    profiles_df.to_csv(profiles_path, index=False)

    elbow_path = OUTPUTS_DIR / "kmeans_elbow_silhouette.png"
    dendro_path = OUTPUTS_DIR / "agglomerative_dendrogram.png"
    pca_path = OUTPUTS_DIR / "clusters_pca_2d.png"

    plot_kmeans_elbow_silhouette(tuning["kmeans_trials_df"], selected_k, elbow_path)
    plot_agglomerative_dendrogram(X_agg, dendro_path, p=30)
    pca_2d = plot_clusters_pca_2d(
        X_full,
        final_labels,
        pca_path,
        plot_sample_size=DEFAULT_SILHOUETTE_SAMPLE_SIZE,
        random_state=random_state,
    )

    tuned_params = {
        algo: json.loads(rec["parameters"])
        for algo, rec in tuning["best_records"].items()
    }
    artifacts = {
        "preprocessor": preprocessor,
        "kmeans_model": final_kmeans_model,
        "pca_2d": pca_2d,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "feature_names": feature_names,
        "selected_k": selected_k,
        "tuned_params": tuned_params,
        "baseline_vs_tuned": baseline_vs_tuned_df,
        "cluster_profiles": profiles_df,
        "segment_summaries": segment_summaries,
        "random_state": random_state,
        "sampling": {
            "kmeans": len(X_full),
            "agglomerative": len(X_agg),
            "dbscan": len(X_dbscan),
            "silhouette": silhouette_sample_size,
        },
        "posthoc_note": (
            "ADR and IsCanceled were strictly excluded from feature preprocessing, "
            "model fitting, and hyperparameter selection, and computed post-hoc "
            "for descriptive business profiling only."
        ),
    }
    joblib.dump(artifacts, ARTIFACTS_PATH)

    print_clustering_report(baseline_vs_tuned_df, profiles_df, segment_summaries)
    print(f"\nSaved artifacts to: {ARTIFACTS_PATH}")
    print(f"Saved outputs to:   {OUTPUTS_DIR}")
    return artifacts


def print_clustering_report(
    baseline_vs_tuned_df: pd.DataFrame,
    profiles_df: pd.DataFrame,
    segment_summaries: dict[int, str],
) -> None:
    """Print baseline vs. tuned metrics and plain-English segment summaries."""
    print("\n=== Baseline vs. Tuned Clustering Metrics ===")
    print(baseline_vs_tuned_df.to_string(index=False))

    print("\n=== Discovered K-Means Customer Segments ===")
    for _, row in profiles_df.iterrows():
        cid = int(row["cluster"])
        share = float(row["share_pct"])
        count = int(row["booking_count"])
        posthoc_parts: list[str] = []
        if "posthoc_avg_adr" in profiles_df.columns:
            posthoc_parts.append(f"post-hoc avg ADR={row['posthoc_avg_adr']:.2f}")
        if "posthoc_cancellation_rate_pct" in profiles_df.columns:
            posthoc_parts.append(
                f"post-hoc cancel rate={row['posthoc_cancellation_rate_pct']:.1f}%"
            )
        posthoc_str = f" [{', '.join(posthoc_parts)}]" if posthoc_parts else ""
        print(
            f"Cluster {cid} ({count:,} bookings, {share:.1f}%): "
            f"{segment_summaries[cid]}{posthoc_str}"
        )


def evaluate_clustering_artifacts(
    artifact_path: Path | str = ARTIFACTS_PATH,
    data_path: Path | str | None = None,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Load saved clustering artifacts and print evaluation report (or run if missing)."""
    path = Path(artifact_path)
    if not path.exists():
        print(f"Artifact '{path}' not found. Running clustering pipeline first...")
        return run_clustering_pipeline(data_path=data_path, random_state=random_state)

    artifacts = joblib.load(path)
    print_clustering_report(
        artifacts["baseline_vs_tuned"],
        artifacts["cluster_profiles"],
        artifacts["segment_summaries"],
    )
    return artifacts


def main() -> None:
    parser = argparse.ArgumentParser(
        description="City Hotel (H2) unsupervised clustering pipeline"
    )
    parser.add_argument("--data-path", type=str, default=None)
    parser.add_argument("--agg-sample", type=int, default=DEFAULT_AGG_SAMPLE_SIZE)
    parser.add_argument("--dbscan-sample", type=int, default=DEFAULT_DBSCAN_SAMPLE_SIZE)
    parser.add_argument(
        "--sil-sample", type=int, default=DEFAULT_SILHOUETTE_SAMPLE_SIZE
    )
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    args = parser.parse_args()

    run_clustering_pipeline(
        data_path=args.data_path,
        agg_sample_size=args.agg_sample,
        dbscan_sample_size=args.dbscan_sample,
        silhouette_sample_size=args.sil_sample,
        random_state=args.seed,
    )


if __name__ == "__main__":
    main()