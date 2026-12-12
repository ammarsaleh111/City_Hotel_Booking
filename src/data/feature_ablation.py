
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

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


FEATURE_GROUPS = {
    "baseline": [],

    "guest_information": [
        "HasChildren",
        "HasBabies",
        "IsFamily",
        "IsSoloTraveler",
    ],

    "booking_history": [
        "TotalPreviousBookings",
        "PreviousCancellationRate",
    ],

    "log_transformations": [
        "LogLeadTime",
        "LogPreviousBookings",
        "LogPreviousCancellations",
    ],

    "stay_behavior": [
        "WeekendRatio",
    ],

    "booking_channel": [
        "HasAgent",
    ],

    "seasonality": [
        "ArrivalMonthSin",
        "ArrivalMonthCos",
    ],
}


def run_ablation():

    data = prepare_classification_data(
        load_data(),
        random_state=SEED
    )

    X = add_features(data.X_train.copy())

    folds = build_cv_folds(data, 3, SEED)

    models = build_baseline_models(SEED)

    selected_models = [
        "logistic_regression",
        "catboost",
    ]

    groups = FEATURE_GROUPS.copy()

    groups["all_features"] = [
        feature
        for group in FEATURE_GROUPS.values()
        for feature in group
    ]

    results = []

    for name in selected_models:

        for group_name, extra_features in groups.items():

            print(
                f"\nEvaluating {name}: {group_name}",
                flush=True
            )

            selected_columns = (
                list(FEATURES) + extra_features
            )

            X_selected = X[selected_columns]

            preprocessor = build_classification_preprocessor()

            transformers = []

            for label, transformer, columns in preprocessor.transformers:

                if label == "numeric":
                    columns = list(columns) + extra_features

                transformers.append(
                    (label, transformer, columns)
                )

            preprocessor.set_params(
                transformers=transformers
            )

            pipeline = Pipeline([
                ("preprocessor", preprocessor),
                ("model", clone(models[name])),
            ])

            scores = cross_validate(
                pipeline,
                X_selected,
                data.y_train,
                cv=folds,
                scoring=SCORING,
                n_jobs=1,
                error_score="raise"
            )

            result = {
                "model": name,
                "feature_group": group_name,
                "features": len(selected_columns),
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

    baseline = results[
        results["feature_group"] == "baseline"
    ].set_index("model")["f1"]

    results["f1_improvement"] = (
        results["f1"] -
        results["model"].map(baseline)
    )

    output = Path("outputs/feature_engineering")
    output.mkdir(parents=True, exist_ok=True)

    results.to_csv(
        output / "ablation_results.csv",
        index=False
    )

    for name in selected_models:

        model_results = results[
            results["model"] == name
        ].sort_values("f1_improvement")

        changes = model_results["f1_improvement"] * 100

        colors = [
            "#16a34a" if value > 0
            else "#dc2626" if value < 0
            else "#64748b"
            for value in changes
        ]

        fig, ax = plt.subplots(figsize=(10, 6))

        bars = ax.barh(
            model_results["feature_group"],
            changes,
            color=colors
        )

        ax.bar_label(
            bars,
            fmt="%+.2f",
            padding=4
        )

        ax.axvline(0, color="black")
        ax.margins(x=0.25)

        ax.set_title(
            f"Feature Group Analysis - {name}"
        )

        ax.set_xlabel(
            "F1-Score Change (Percentage Points)"
        )

        plt.tight_layout()

        plt.savefig(
            output / f"ablation_{name}.png",
            dpi=300
        )

        plt.close()

    print("\nFEATURE ABLATION RESULTS")

    print(
        results[
            [
                "model",
                "feature_group",
                "features",
                "f1",
                "f1_improvement",
            ]
        ].to_string(index=False)
    )

    print("\nResults saved to:", output)


if __name__ == "__main__":
    run_ablation()
