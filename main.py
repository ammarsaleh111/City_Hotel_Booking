import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="Hotel booking ML project")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("preprocess", help="Prepare the shared cleaned dataset")

    cluster_parser = subparsers.add_parser(
        "cluster",
        help="Run unsupervised clustering (baseline vs. tuned, plots, and profiles)",
    )
    cluster_parser.add_argument("--data-path", type=str, default=None)
    cluster_parser.add_argument("--agg-sample", type=int, default=5000)
    cluster_parser.add_argument("--dbscan-sample", type=int, default=10000)
    cluster_parser.add_argument("--sil-sample", type=int, default=10000)
    cluster_parser.add_argument("--seed", type=int, default=42)

    tune_parser = subparsers.add_parser(
        "tune",
        help="Run hyperparameter tuning for a specific task",
    )
    tune_parser.add_argument(
        "--task",
        choices=["clustering"],
        required=True,
        help="Task to tune",
    )
    tune_parser.add_argument("--data-path", type=str, default=None)
    tune_parser.add_argument("--agg-sample", type=int, default=5000)
    tune_parser.add_argument("--dbscan-sample", type=int, default=10000)
    tune_parser.add_argument("--sil-sample", type=int, default=10000)
    tune_parser.add_argument("--seed", type=int, default=42)

    eval_parser = subparsers.add_parser(
        "evaluate",
        help="Display saved evaluation metrics and interpretations for a task",
    )
    eval_parser.add_argument(
        "--task",
        choices=["clustering"],
        required=True,
        help="Task to evaluate",
    )
    eval_parser.add_argument("--data-path", type=str, default=None)
    eval_parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    if args.command == "preprocess":
        from src.data.prepare_data import main as prepare_data

        prepare_data()
    elif args.command == "cluster":
        from src.clustering.cluster import run_clustering_pipeline

        run_clustering_pipeline(
            data_path=args.data_path,
            agg_sample_size=args.agg_sample,
            dbscan_sample_size=args.dbscan_sample,
            silhouette_sample_size=args.sil_sample,
            random_state=args.seed,
        )
    elif args.command == "tune":
        if args.task == "clustering":
            from src.tuning.clustering.clustering import run_tuning_cli

            run_tuning_cli(
                data_path=args.data_path,
                agg_sample_size=args.agg_sample,
                dbscan_sample_size=args.dbscan_sample,
                silhouette_sample_size=args.sil_sample,
                random_state=args.seed,
            )
    elif args.command == "evaluate":
        if args.task == "clustering":
            from src.clustering.cluster import evaluate_clustering_artifacts

            evaluate_clustering_artifacts(
                data_path=args.data_path,
                random_state=args.seed,
            )


if __name__ == "__main__":
    main()