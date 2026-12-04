"""Compare original and PCA representations for City Hotel cancellation classification."""

from src.classification.preprocessing import prepare_classification_data
from src.data.loader import load_data
from src.tuning.classification.search import (
    SCORING, classification_cv_folds, models, pipeline_for, search_spaces,
)
from src.tuning.pca_experiment import OUTPUT_DIR, SEED, pca_arguments, run_pca_experiment


def run(*, cv_folds=3, jobs=1, sample_rows=None, output_dir=OUTPUT_DIR):
    data = prepare_classification_data(load_data(), random_state=SEED)
    scoring = {metric: SCORING[metric] for metric in ("f1", "precision", "recall", "roc_auc")}
    scoring["average_precision"] = SCORING["pr_auc"]
    return run_pca_experiment(
        task="classification", model_name="logistic_regression",
        pipeline=pipeline_for(models(SEED)["logistic_regression"]),
        model_grid=search_spaces()["logistic_regression"], data=data,
        folds=classification_cv_folds(data, cv_folds, SEED), scoring=scoring, selection="f1",
        output_dir=output_dir, jobs=jobs, sample_rows=sample_rows,
    )


if __name__ == "__main__":
    run(**vars(pca_arguments(__doc__)))
