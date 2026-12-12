
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

output = Path("outputs/feature_engineering")

df = pd.read_csv(output / "experiment_results.csv")

df["model"] = df["model"].str.replace("_", " ").str.title()

metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]

for metric in metrics:

    comparison = df.pivot(
        index="model",
        columns="version",
        values=metric
    )

    ax = comparison[["baseline", "enhanced"]].plot(
        kind="bar",
        figsize=(10, 6),
        color=["#64748b", "#2563eb"],
        width=0.65
    )

    ax.set_title(
        f"Baseline vs Enhanced - {metric.upper()}"
    )

    ax.set_ylabel(metric.upper())
    ax.set_xlabel("Machine Learning Model")
    ax.set_ylim(0, 1.05)

    for container in ax.containers:
        ax.bar_label(
            container,
            fmt="%.3f",
            padding=3
        )

    plt.xticks(rotation=15)
    plt.legend(["Baseline", "Enhanced"])
    plt.grid(axis="y", alpha=0.2)
    plt.tight_layout()

    plt.savefig(
        output / f"{metric}_comparison.png",
        dpi=300
    )

    plt.close()

comparison = pd.read_csv(
    output / "feature_comparison.csv"
)

comparison["model"] = (
    comparison["model"]
    .str.replace("_", " ")
    .str.title()
)

changes = comparison["f1_improvement"] * 100

colors = [
    "#16a34a" if value > 0 else "#dc2626"
    for value in changes
]

fig, ax = plt.subplots(figsize=(10, 6))

bars = ax.barh(
    comparison["model"],
    changes,
    color=colors
)

ax.bar_label(bars, fmt="%+.2f", padding=4)
ax.axvline(0, color="black")
ax.margins(x=0.2)

ax.set_title("Impact of Feature Engineering on F1-Score")
ax.set_xlabel("F1-Score Change (Percentage Points)")

plt.tight_layout()

plt.savefig(
    output / "f1_improvement.png",
    dpi=300
)

plt.close()

print("All feature engineering plots saved successfully.")
