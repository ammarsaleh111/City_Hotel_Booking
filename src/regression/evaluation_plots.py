
"""Generate evaluation plots for the saved ADR regression model."""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from src.data.loader import load_data
from src.regression.preprocessing import prepare_regression_data


ROOT = Path(__file__).resolve().parents[2]
ARTIFACT = ROOT / "artifacts" / "adr_best_pipeline.joblib"
RESULTS_DIR = ROOT / "outputs" / "regression"
PLOTS_DIR = RESULTS_DIR / "plots"


def run():
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    if not ARTIFACT.exists():
        raise FileNotFoundError(
            f"Saved model not found: {ARTIFACT}"
        )

    print("Loading saved regression pipeline...")
    model = joblib.load(ARTIFACT)

    print("Recreating the original test split...")
    data = prepare_regression_data(
        load_data(),
        random_state=382,
    )

    print("Generating predictions...")
    predictions = model.predict(data.X_test)

    actual = data.y_test
    residuals = actual - predictions

    mae = mean_absolute_error(actual, predictions)
    rmse = mean_squared_error(actual, predictions) ** 0.5
    r2 = r2_score(actual, predictions)

    print("\nTest evaluation:")
    print(f"MAE:  {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2:   {r2:.4f}")

    # Save actual and predicted values.
    results = pd.DataFrame({
        "actual_ADR": actual.to_numpy(),
        "predicted_ADR": predictions,
        "residual": residuals.to_numpy(),
    })

    results.to_csv(
        RESULTS_DIR / "test_predictions.csv",
        index=False,
    )

    # 1. Actual vs predicted.
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(actual, predictions, alpha=0.3)
    lower = min(actual.min(), predictions.min())
    upper = max(actual.max(), predictions.max())
    ax.plot([lower, upper], [lower, upper], "r--")
    ax.set(
        title="Actual vs Predicted ADR",
        xlabel="Actual ADR",
        ylabel="Predicted ADR",
    )
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "actual_vs_predicted.png", dpi=300)
    plt.close(fig)

    # 2. Residuals vs predicted.
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(predictions, residuals, alpha=0.3)
    ax.axhline(0, color="red", linestyle="--")
    ax.set(
        title="Residuals vs Predicted ADR",
        xlabel="Predicted ADR",
        ylabel="Residual (Actual - Predicted)",
    )
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "residuals_vs_predicted.png", dpi=300)
    plt.close(fig)

    # 3. Residual distribution.
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.hist(residuals, bins=40, edgecolor="black")
    ax.axvline(0, color="red", linestyle="--")
    ax.set(
        title="Distribution of Prediction Errors",
        xlabel="Residual",
        ylabel="Frequency",
    )
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "residual_distribution.png", dpi=300)
    plt.close(fig)

    # 4. Model comparison using the existing report.
    comparison_file = RESULTS_DIR / "comparison.csv"

    if comparison_file.exists():
        comparison = pd.read_csv(comparison_file)

        comparison = comparison.dropna(
            subset=["test_mae", "test_r2"]
        ).copy()

        comparison["label"] = (
            comparison["model"] + " (" + comparison["version"] + ")"
        )

        fig, axes = plt.subplots(1, 2, figsize=(13, 6))

        axes[0].bar(
            comparison["label"],
            comparison["test_mae"],
        )
        axes[0].set_title("Test MAE Comparison")
        axes[0].set_ylabel("MAE")
        axes[0].tick_params(axis="x", rotation=45)

        axes[1].bar(
            comparison["label"],
            comparison["test_r2"],
        )
        axes[1].set_title("Test R² Comparison")
        axes[1].set_ylabel("R²")
        axes[1].tick_params(axis="x", rotation=45)

        fig.tight_layout()
        fig.savefig(
            PLOTS_DIR / "model_comparison.png",
            dpi=300,
        )
        plt.close(fig)

    print(f"\nEvaluation plots saved to: {PLOTS_DIR}")


if __name__ == "__main__":
    run()
