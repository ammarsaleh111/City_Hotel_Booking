"""Compare original and PCA features for City Hotel cancellation classification.

Run from the project root:
    python -m src.tuning.classification.pca
    python -m src.tuning.classification.pca --accuracy --jobs 4
"""

from src.tuning.pca_experiment import pca_arguments, run_classification_pca

run = run_classification_pca


def main() -> None:
    args = pca_arguments(__doc__, allow_accuracy=True)
    comparison = run(**vars(args), save_artifact=args.sample_rows is None)
    columns = {
        "representation": "Representation",
        "output_features": "Features",
        "cv_f1": "F1",
        "cv_precision": "Precision",
        "cv_recall": "Recall",
        "cv_roc_auc": "ROC AUC",
    }
    summary = comparison[list(columns)].rename(columns=columns)
    if args.accuracy:
        summary.insert(2, "Accuracy", comparison["cv_accuracy"])

    winner = comparison.loc[comparison["selected_for_task"], "representation"].item()
    metric = "accuracy" if args.accuracy else "F1"
    print(f"\nCancellation classification - selected by mean CV {metric}: {winner}")
    print(summary.to_string(index=False, float_format=lambda score: f"{score:.4f}"))


if __name__ == "__main__":
    main()
