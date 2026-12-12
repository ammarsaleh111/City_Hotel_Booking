
from pathlib import Path

import pandas as pd

from sklearn.base import clone
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline

from src.data.loader import load_data
from src.data.feature_engineering import add_features

from src.classification.preprocessing import (
    SEED,
    FEATURES,
    prepare_classification_data,
    build_classification_preprocessor,
)

from src.classification.models import build_baseline_models

from src.classification.classification import (
    build_cv_folds,
    SCORING,
)


def run_experiment():
    data = prepare_classification_data(
        load_data(),
        random_state=SEED
    )

    X_baseline = data.X_train.copy()
    X_enhanced = add_features(X_baseline)

    additional_features = [
        col for col in X_enhanced.columns
        if col not in FEATURES
    ]

    X_enhanced = X_enhanced[
        FEATURES + additional_features
    ]

    folds = build_cv_folds(data, 3, SEED)
    models = build_baseline_models(SEED)

    results = []

    print("Baseline features:", X_baseline.shape[1])
    print("Enhanced features:", X_enhanced.shape[1])
    print("Additional features:", additional_features)

    for name, model in models.items():

        for version, X in [
            ("baseline", X_baseline),
            ("enhanced", X_enhanced)
        ]:

            print(f"\nEvaluating {name}: {version}", flush=True)

            preprocessor = build_classification_preprocessor()

            if version == "enhanced":
                transformers = []

                for label, transformer, columns in preprocessor.transformers:

                    if label == "numeric":
                        columns = list(columns) + additional_features

                    transformers.append(
                        (label, transformer, columns)
                    )

                preprocessor.set_params(
                    transformers=transformers
                )

            pipeline = Pipeline([
                ("preprocessor", preprocessor),
                ("model", clone(model))
            ])

            scores = cross_validate(
                pipeline,
                X,
                data.y_train,
                cv=folds,
                scoring=SCORING,
                n_jobs=1,
                error_score="raise"
            )

            result = {
                "model": name,
                "version": version,
                "features": X.shape[1]
            }

            for metric in SCORING:
                result[metric] = scores[
                    f"test_{metric}"
                ].mean()

                result[f"{metric}_std"] = scores[
                    f"test_{metric}"
                ].std()

            results.append(result)

            print(f"F1: {result['f1']:.4f}")
            print(f"Accuracy: {result['accuracy']:.4f}")

    results = pd.DataFrame(results)

    comparison = results.pivot(
        index="model",
        columns="version",
        values="f1"
    ).reset_index()

    comparison["f1_improvement"] = (
        comparison["enhanced"] -
        comparison["baseline"]
    )

    comparison = comparison.sort_values(
        "f1_improvement",
        ascending=False
    )

    output = Path("outputs/feature_engineering")
    output.mkdir(parents=True, exist_ok=True)

    results.to_csv(
        output / "experiment_results.csv",
        index=False
    )

    comparison.to_csv(
        output / "feature_comparison.csv",
        index=False
    )

    print("\nFEATURE ENGINEERING COMPARISON")
    print(comparison.to_string(index=False))
    print("\nResults saved to:", output)


if __name__ == "__main__":
    run_experiment()
