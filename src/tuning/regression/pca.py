"""Compare original and PCA representations for City Hotel ADR Ridge regression."""

from src.data.loader import load_data
from src.regression.preprocessing import prepare_regression_data
from src.tuning.pca_experiment import OUTPUT_DIR, SEED, pca_arguments, run_pca_experiment
from src.tuning.regression.search import (
    SCORING, build_pipeline, get_models, get_search_spaces, regression_cv_folds,
)


def run(*, cv_folds=3, jobs=1, sample_rows=None, output_dir=OUTPUT_DIR, save_artifact=False):
    data = prepare_regression_data(load_data(), random_state=SEED)
    return run_pca_experiment(
        task="regression", model_name="ridge", pipeline=build_pipeline(get_models(SEED)["ridge"]),
        model_grid=get_search_spaces()["ridge"], data=data,
        folds=regression_cv_folds(data, cv_folds), scoring=SCORING, selection="mae",
        output_dir=output_dir, jobs=jobs, sample_rows=sample_rows,
        save_artifact=save_artifact,
    )


if __name__ == "__main__":
    args = pca_arguments(__doc__)
    run(**vars(args), save_artifact=args.sample_rows is None)
