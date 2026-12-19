# CSE382 — Hotel Booking Demand (City Hotel H2)

This project uses the City Hotel H2 dataset for ADR regression, booking cancellation classification, and exploratory clustering.

## Setup

From the project root, install the dependencies and optionally regenerate the cleaned H2 data.

```powershell
python -m pip install -r requirements.txt
python main.py preprocess
```

Scikit-learn is pinned to 1.7.2 to match the saved regression pipeline. Keep this version when loading saved model artifacts.

The models load `data/raw/H2.csv` through the shared loader. It validates the column count and recognizes the documented header. Shared cleaning normalizes text and missing tokens, converts numeric values and the reservation status date, and preserves duplicate bookings. The supervised splitters keep identical predictor profiles together. Regression excludes invalid ADR and zero-night records. The model pipelines impute, scale, and encode their task-specific predictors within each CV training fold.

## Run hyperparameter optimization

```powershell
python -m src.tuning.regression.search --cv-folds 3 --search-iterations 12
python -m src.tuning.classification.search --cv-folds 3 --search-iterations 12
```

The original `python -m src.regression.regression` and `python -m src.classification.classification` commands call the same workflows. CV-only is the default. Use `--search-iterations 1 --cv-folds 2` to check the workflow before running a bigger search. The iteration limit applies to each Random Forest and XGBoost search. Both linear models always run their full grids. `--jobs 2` allows two concurrent CV fits when memory allows. The default seed is 382.

| Task | Models | Selection metric |
| --- | --- | --- |
| ADR regression | Ridge, Random Forest, XGBoost | Lowest grouped CV MAE. Also reports RMSE and R². |
| Cancellation classification | Logistic Regression, Random Forest, XGBoost | Highest stratified grouped CV F1 for cancellations. Also reports accuracy, precision, recall, ROC-AUC, and average precision. |

1. Score each existing fixed baseline using the task’s shared training folds. This gives a reference with the same inputs and evaluation metric as the search.
2. Grid-search Ridge’s regularization strength and Logistic Regression’s inverse regularization strength and class weighting. Randomly sample forest settings such as tree count, depth, minimum leaf size, and feature sampling. Randomly sample XGBoost settings such as tree count, depth, learning rate, sampling fractions, minimum child weight, and L2 regularization.
3. Keep the best CV candidate for each family. Compare each tuned model against its own baseline and compare all six runs within each task. Prefer a baseline on an exact tie. Positive `cv_improvement` means lower MAE for regression or higher F1 for classification.
4. After choosing the protocol, rerun with the same seed, folds, and budget plus `--evaluate-test`. The CV ranking is fixed before test scoring. Each configuration is fitted on the complete training portion for final comparison. The selected fitted pipeline is saved under `artifacts/`.

### Read the results

CV-only reports are written under `outputs/regression/tuning/` and `outputs/classification/tuning/`. Final evaluation reports are written in the corresponding task directories.

- `comparison.csv` records baseline and tuned metrics, parameter values, fold variability, and runtime. Final reports include holdout metrics and final training time.
- `search_trials.csv` records every searched configuration, per-fold and aggregate metrics, runtime, and the candidate selected for each model.
- The task modules and CLI arguments define the split, search spaces, seed, selection rule, and holdout status.
- Final classification includes confusion counts for every run and a separate `confusion_matrix.csv` for the selected classifier. Average precision is the reported PR summary.

The current classification feature set includes `DepositType`. Verify that the stored value is available at the original booking point before treating final scores as representative of production. Regression retains positive ADR outliers, so compare MAE with RMSE before interpreting gains.

## Supervised PCA experiments

Run both tasks from the project root to create the four-row comparison.

```powershell
python -m src.tuning.pca_experiment
```

For a quick check or to run one task independently, use these commands.

```powershell
python -m src.tuning.pca_experiment --sample-rows 1500
python -m src.tuning.regression.pca
python -m src.tuning.classification.pca
```

The experiment reuses seed 382, the task's original train/holdout split, and the original grouped CV splitter. Both representations use the same dense encoding and model grid. The PCA representation additionally searches 80%, 90%, and 95% explained variance using the full SVD solver. The training-only sample retains the original fold assignments of its sampled rows. Use `--cv-folds` to change the fold count, `--jobs` to set concurrency, or `--output-dir` to save reports elsewhere.

- Ridge selects the lowest grouped CV MAE and also reports RMSE and R². Its grid searches `alpha`.
- Logistic Regression selects the highest stratified grouped CV F1 for cancellations and also reports precision, recall, ROC-AUC, and average precision. Its grid searches `C` and `class_weight`.
- The combined run writes `outputs/pca/comparison.csv`. Each task subdirectory includes its two-row comparison, complete grid results with per-fold scores and fit times, and the cumulative explained-variance plot. Sampled runs use `outputs/pca/smoke_<rows>/` by default.
- Component counts and variance retained describe the selected PCA pipeline refitted on the experiment's training partition. The plot shows the full variance curve for that training encoding and marks the threshold and actual retained component count.
- A full run also saves the best PCA-representation pipeline for each task to `artifacts/classification_pca_pipeline.joblib` and `artifacts/adr_pca_pipeline.joblib`. Each contains fitted preprocessing, PCA, and estimator steps, trained on the task's training partition. Sampled runs deliberately do not save model artifacts.
- The backend loads and validates these PCA pipelines at startup without changing the existing prediction models. Check `GET /api/models/artifacts` to confirm both production and PCA artifacts are available.

## Candidate hyperparameter validation

The candidate summary and detailed candidate metrics/fold scores are in `outputs/candidate_validation_20261215/comparison_summary.csv` and `outputs/candidate_validation_20261215/candidate_metrics.csv`.
