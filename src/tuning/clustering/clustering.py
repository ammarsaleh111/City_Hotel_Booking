"""Unsupervised hyperparameter search and segmentation for City Hotel (H2).

Run from project root:
    python -m src.clustering.cluster
    python -m src.clustering.cluster --sample-size 2500 --search-iterations 12 --fit-final
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from importlib.metadata import version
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
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import ParameterGrid, ParameterSampler
from sklearn.pipeline import Pipeline

from src.clustering.preprocessing import (
    FEATURES,
    SEED,
    build_clustering_preprocessor,
    make_clustering_table,
)
from src.data.loader import load_data

ROOT = Path(__file__).resolve().parents[3]
RESULTS_DIR = ROOT / "outputs" / "clustering"
ARTIFACT = ROOT / "artifacts" / "clustering_best_pipeline.joblib"
INDUCTIVE_MODELS = ("kmeans", "gmm")
GRID_MODELS = {"kmeans"}


@dataclass
class ClusteringSearchReport:
    comparison: pd.DataFrame
    trials: pd.DataFrame
    best_params: dict[tuple[str, str], dict]
    search_plans: dict


def get_baselines() -> dict[str, dict]:
    """Fixed reference settings per clustering family."""
    return {
        "kmeans": {"n_clusters": 3, "init": "k-means++", "n_init": 10},
        "agglomerative": {"n_clusters": 3, "linkage": "ward", "metric": "euclidean"},
        "gmm": {"n_clusters": 3, "covariance_type": "diag", "reg_covar": 1e-5},
    }


def get_search_spaces() -> dict[str, dict | list[dict]]:
    """Valid unsupervised search spaces per algorithm."""
    return {
        "kmeans": {
            "n_clusters": [2, 3, 4, 5, 6, 7, 8],
            "init": ["k-means++", "random"],
            "n_init": [10],
        },
        "agglomerative": [
            {
                "n_clusters": [2, 3, 4, 5, 6, 7, 8],
                "linkage": ["ward"],
                "metric": ["euclidean"],
            },
            {
                "n_clusters": [2, 3, 4, 5, 6, 7, 8],
                "linkage": ["average", "complete"],
                "metric": ["euclidean", "cosine"],
            },
        ],
        "gmm": {
            "n_clusters": [2, 3, 4, 5, 6, 7, 8],
            "covariance_type": ["diag", "spherical", "tied"],
            "reg_covar": [1e-6, 1e-5, 1e-4],
        },
    }


def build_estimator(algorithm: str, params: dict, seed: int):
    """Instantiate an unfitted clustering estimator."""
    if algorithm == "kmeans":
        return KMeans(
            n_clusters=int(params["n_clusters"]),
            init=params.get("init", "k-means++"),
            n_init=int(params.get("n_init", 10)),
            random_state=seed,
        )
    if algorithm == "agglomerative":
        return AgglomerativeClustering(
            n_clusters=int(params["n_clusters"]),
            linkage=params["linkage"],
            metric=params.get("metric", "euclidean"),
        )
    if algorithm == "gmm":
        return GaussianMixture(
            n_components=int(params["n_clusters"]),
            covariance_type=params["covariance_type"],
            reg_covar=float(params.get("reg_covar", 1e-5)),
            n_init=1,
            max_iter=150,
            random_state=seed,
        )
    raise ValueError(f"Unknown clustering algorithm: {algorithm}")


def score_clustering(X: np.ndarray, labels: np.ndarray, seed: int) -> dict:
    """Compute internal unsupervised metrics without any target labels."""
    unique = np.unique(labels)
    if len(unique) < 2 or len(unique) >= len(X):
        return {
            "silhouette": float("-inf"),
            "davies_bouldin": float("inf"),
            "calinski_harabasz": float("-inf"),
            "n_clusters_found": int(len(unique)),
        }
    try:
        sil = float(silhouette_score(
            X, labels, sample_size=min(1000, len(X)), random_state=seed,
        ))
    except ValueError:
        sil = float("-inf")
    try:
        db = float(davies_bouldin_score(X, labels))
    except ValueError:
        db = float("inf")
    try:
        ch = float(calinski_harabasz_score(X, labels))
    except ValueError:
        ch = float("-inf")
    return {
        "silhouette": sil,
        "davies_bouldin": db,
        "calinski_harabasz": ch,
        "n_clusters_found": int(len(unique)),
    }


def _rank_key(metrics: dict) -> tuple[float, float]:
    """Higher Silhouette wins; lower Davies-Bouldin breaks ties."""
    return (metrics["silhouette"], -metrics["davies_bouldin"])


def compare_clustering(
    X_sample: np.ndarray,
    *,
    search_iterations: int,
    seed: int,
) -> ClusteringSearchReport:
    """Evaluate baselines and tuned candidates on the same shared sample."""
    baselines = get_baselines()
    spaces = get_search_spaces()
    rows, trials, configured_params, plans = [], [], {}, {}

    for name, baseline in baselines.items():
        print(f"\n=== {name} ===", flush=True)
        start = time.perf_counter()
        labels = build_estimator(name, baseline, seed).fit_predict(X_sample)
        base_metrics = score_clustering(X_sample, labels, seed)
        base_seconds = round(time.perf_counter() - start, 3)

        rows.append({
            "model": name,
            "version": "baseline",
            **base_metrics,
            "fit_seconds": base_seconds,
            "parameters": json.dumps(baseline, sort_keys=True),
        })
        configured_params[(name, "baseline")] = baseline
        print(
            f"Baseline silhouette: {base_metrics['silhouette']:.4f} | "
            f"DB: {base_metrics['davies_bouldin']:.4f}",
            flush=True,
        )

        space = spaces[name]
        full_grid = list(ParameterGrid(space))
        combinations = len(full_grid)
        if name in GRID_MODELS or combinations <= search_iterations:
            strategy = "grid"
            candidates = full_grid
        else:
            strategy = "randomized"
            candidates = list(ParameterSampler(
                space, n_iter=search_iterations, random_state=seed,
            ))

        print(
            f"Running {strategy} search ({len(candidates)} of {combinations} settings).",
            flush=True,
        )
        model_trials = []
        best_idx = -1
        best_key = (float("-inf"), float("-inf"))
        search_start = time.perf_counter()

        for idx, params in enumerate(candidates):
            t0 = time.perf_counter()
            labels = build_estimator(name, params, seed).fit_predict(X_sample)
            metrics = score_clustering(X_sample, labels, seed)
            elapsed = round(time.perf_counter() - t0, 3)
            trial = {
                "model": name,
                "candidate": idx + 1,
                "strategy": strategy,
                "selected_for_model": False,
                **metrics,
                "fit_seconds": elapsed,
                "parameters": json.dumps(params, sort_keys=True),
            }
            model_trials.append(trial)
            key = _rank_key(metrics)
            if np.isfinite(metrics["silhouette"]) and key > best_key:
                best_key = key
                best_idx = idx

        if best_idx < 0:
            raise RuntimeError(f"No valid {name} clustering produced finite Silhouette.")

        model_trials[best_idx]["selected_for_model"] = True
        trials.extend(model_trials)
        winner = model_trials[best_idx]
        winner_params = json.loads(winner["parameters"])
        configured_params[(name, "tuned")] = winner_params
        plans[name] = {
            "strategy": strategy,
            "possible_candidates": combinations,
            "evaluated_candidates": len(candidates),
            "search_space": space,
        }
        rows.append({
            "model": name,
            "version": "tuned",
            "silhouette": winner["silhouette"],
            "davies_bouldin": winner["davies_bouldin"],
            "calinski_harabasz": winner["calinski_harabasz"],
            "n_clusters_found": winner["n_clusters_found"],
            "fit_seconds": round(time.perf_counter() - search_start, 3),
            "parameters": winner["parameters"],
        })
        print(
            f"Tuned silhouette: {winner['silhouette']:.4f} | "
            f"DB: {winner['davies_bouldin']:.4f} | {winner_params}",
            flush=True,
        )

    comparison = pd.DataFrame(rows)
    base_sil = (
        comparison.loc[comparison["version"].eq("baseline")]
        .set_index("model")["silhouette"]
    )
    comparison["silhouette_improvement"] = (
        comparison["silhouette"] - comparison["model"].map(base_sil)
    )
    # Baseline precedes tuned on exact ties so tuning must strictly improve.
    comparison = comparison.sort_values(
        ["silhouette", "davies_bouldin", "version"],
        ascending=[False, True, True],
        kind="stable",
    ).reset_index(drop=True)
    return ClusteringSearchReport(
        comparison=comparison,
        trials=pd.DataFrame(trials),
        best_params=configured_params,
        search_plans=plans,
    )


def save_profiles(X_raw: pd.DataFrame, labels: np.ndarray, output_dir: Path) -> None:
    """Save descriptive cluster profiles using booking-time features only."""
    summary = X_raw.copy()
    summary["cluster"] = labels
    counts = summary.groupby("cluster").size().rename("bookings")
    means = summary.groupby("cluster")[[
        "LeadTime", "TotalStayNights", "TotalGuests", "PreviousCancellations",
    ]].mean().add_prefix("mean_")
    cats = ["MarketSegment", "DepositType", "ReservedRoomType"]
    modes = summary.groupby("cluster")[cats].agg(
        lambda s: s.mode(dropna=True).iat[0] if not s.mode(dropna=True).empty else "Unknown"
    ).add_prefix("most_common_")
    profiles = pd.concat([counts, means, modes], axis=1)
    profiles["share"] = profiles["bookings"] / len(summary)
    profiles.to_csv(output_dir / "cluster_profiles.csv")


def save_figures(
    X_sample: np.ndarray,
    labels_sample: np.ndarray,
    model_name: str,
    seed: int,
    output_dir: Path,
    dendrogram_rows: int = 100,
) -> None:
    """Generate 2D PCA cluster projection and Ward dendrogram for inspection."""
    coords = PCA(n_components=2, random_state=seed).fit_transform(X_sample)
    fig, ax = plt.subplots(figsize=(9, 6))
    scatter = ax.scatter(
        coords[:, 0], coords[:, 1], c=labels_sample, cmap="tab10", s=9, alpha=0.65
    )
    ax.set(
        title=f"Full-data {model_name} segments (PCA projection)",
        xlabel="PC 1",
        ylabel="PC 2",
    )
    fig.colorbar(scatter, ax=ax, label="Cluster")
    fig.tight_layout()
    fig.savefig(output_dir / "clusters_pca.png", dpi=160)
    plt.close(fig)

    n = min(dendrogram_rows, len(X_sample))
    if n >= 3:
        idx = np.random.default_rng(seed).choice(len(X_sample), n, replace=False)
        tree = linkage(X_sample[idx], method="ward")
        fig, ax = plt.subplots(figsize=(11, 5))
        dendrogram(tree, ax=ax, truncate_mode="lastp", p=30)
        ax.set(
            title=f"Hierarchical dendrogram ({n} representative bookings)",
            ylabel="Euclidean linkage distance",
        )
        fig.tight_layout()
        fig.savefig(output_dir / "dendrogram.png", dpi=160)
        plt.close(fig)


def select_inductive_winner(
    comparison: pd.DataFrame, final_model: str
) -> tuple[str, str]:
    """Pick the top-ranked inductive model (supports .predict on new bookings)."""
    allowed = INDUCTIVE_MODELS if final_model == "auto" else (final_model,)
    subset = comparison.loc[comparison["model"].isin(allowed)].reset_index(drop=True)
    if subset.empty:
        raise ValueError(f"No candidate rows found for final_model={final_model!r}")
    return str(subset.loc[0, "model"]), str(subset.loc[0, "version"])


def write_report(
    output_dir: Path,
    report: ClusteringSearchReport,
    total_rows: int,
    sample_indices: np.ndarray,
    metadata: dict,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    in_sample = np.zeros(total_rows, dtype=bool)
    in_sample[sample_indices] = True
    assignments = pd.DataFrame({
        "prepared_row": np.arange(total_rows),
        "in_tuning_sample": in_sample,
    })
    report.comparison.to_csv(output_dir / "comparison.csv", index=False)
    report.trials.to_csv(output_dir / "search_trials.csv", index=False)
    assignments.to_csv(output_dir / "sample_assignments.csv", index=False)
    (output_dir / "metadata.json").write_text(json.dumps({
        **metadata,
        "total_rows": total_rows,
        "sample_rows": int(len(sample_indices)),
        "features": FEATURES,
        "searches": report.search_plans,
        "versions": {
            pkg: version(pkg) for pkg in ("pandas", "numpy", "scikit-learn", "scipy")
        },
    }, indent=2), encoding="utf-8")


def run(
    *,
    sample_size: int = 2500,
    search_iterations: int = 12,
    seed: int = SEED,
    fit_final: bool = False,
    final_model: str = "auto",
) -> pd.DataFrame:
    if sample_size < 30 or search_iterations < 1:
        raise ValueError("sample_size must be >= 30 and search_iterations >= 1")
    if final_model not in ("auto", *INDUCTIVE_MODELS):
        raise ValueError(f"final_model must be one of ('auto', {INDUCTIVE_MODELS})")

    X_raw = make_clustering_table(load_data()).reset_index(drop=True)
    preprocessor = build_clustering_preprocessor()
    X_full = np.asarray(preprocessor.fit_transform(X_raw), dtype="float32")
    if not np.isfinite(X_full).all():
        raise ValueError("Invalid transformed inputs: inspect cleaning/imputation")

    sample_n = min(sample_size, len(X_raw))
    rng = np.random.default_rng(seed)
    sample_indices = rng.choice(len(X_raw), size=sample_n, replace=False)
    X_sample = X_full[sample_indices]

    print(
        f"Rows: {len(X_raw):,} | encoded columns: {X_full.shape[1]} | "
        f"shared sample: {sample_n:,}",
        flush=True,
    )
    report = compare_clustering(
        X_sample, search_iterations=search_iterations, seed=seed
    )
    overall_winner = (
        str(report.comparison.loc[0, "model"]),
        str(report.comparison.loc[0, "version"]),
    )
    inductive_winner = select_inductive_winner(report.comparison, final_model)
    print(
        f"\nTop sample model: {overall_winner[0]} ({overall_winner[1]}) | "
        f"Top inductive model: {inductive_winner[0]} ({inductive_winner[1]})",
        flush=True,
    )

    output_dir = RESULTS_DIR if fit_final else RESULTS_DIR / "tuning"
    output_dir.mkdir(parents=True, exist_ok=True)

    final_params = None
    if fit_final:
        model_name, model_version = inductive_winner
        final_params = report.best_params[(model_name, model_version)]
        pipeline = Pipeline([
            ("preprocessor", build_clustering_preprocessor()),
            ("model", build_estimator(model_name, final_params, seed)),
        ])
        print(
            f"Fitting final {model_name} ({model_version}) on all {len(X_raw):,} rows...",
            flush=True,
        )
        full_labels = pipeline.fit_predict(X_raw)
        ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipeline, ARTIFACT)
        pd.DataFrame({
            "source_row": np.arange(len(X_raw)),
            "cluster": full_labels,
        }).to_csv(output_dir / "full_labels.csv", index=False)
        save_profiles(X_raw, full_labels, output_dir)
        save_figures(X_sample, full_labels[sample_indices], model_name, seed, output_dir)

    write_report(
        output_dir,
        report,
        len(X_raw),
        sample_indices,
        {
            "task": "clustering",
            "selection_metric": "maximum Silhouette; minimum Davies-Bouldin tie-break",
            "random_seed": seed,
            "randomized_search_budget": search_iterations,
            "selected_sample_model": overall_winner[0],
            "selected_sample_version": overall_winner[1],
            "final_fitted": fit_final,
            "final_model": inductive_winner[0] if fit_final else None,
            "final_version": inductive_winner[1] if fit_final else None,
            "final_parameters": final_params,
            "note": "Unsupervised internal scores; no target labels used. "
                    "PCA is for visualization only.",
        },
    )
    print(f"Reports saved to {output_dir}", flush=True)
    return report.comparison


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune City Hotel clustering models")
    parser.add_argument("--sample-size", type=int, default=2500)
    parser.add_argument(
        "--search-iterations",
        type=int,
        default=12,
        help="Candidate budget per randomized search. KMeans uses a full grid.",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--final-model",
        choices=("auto", *INDUCTIVE_MODELS),
        default="auto",
        help="Inductive model family for full-dataset fit (default: best of kmeans/gmm).",
    )
    final_group = parser.add_mutually_exclusive_group()
    final_group.add_argument(
        "--fit-final",
        action="store_true",
        help="Fit the selected inductive model on all rows and save artifacts/plots.",
    )
    final_group.add_argument(
        "--skip-final",
        action="store_false",
        dest="fit_final",
        help="Run sample tuning only (the default).",
    )
    parser.set_defaults(fit_final=False)
    args = parser.parse_args()
    result = run(
        sample_size=args.sample_size,
        search_iterations=args.search_iterations,
        seed=args.seed,
        fit_final=args.fit_final,
        final_model=args.final_model,
    )
    print("\n" + result.to_string(index=False))


if __name__ == "__main__":
    main()