from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

from src.data.loader import load_data
from src.data.prepare_data import clean_dataframe

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "eda"


def run_eda():
    df = clean_dataframe(load_data())

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Dataset shape:", df.shape)
    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicate rows:", df.duplicated().sum())

    print("\nStatistical summary:")
    print(df.describe())

    missing = df.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=False)

    plt.figure(figsize=(10, 6))
    missing.plot(kind="bar")
    plt.title("Missing Values per Column")
    plt.ylabel("Missing Values")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "missing_values.png")
    plt.close()

    plt.figure(figsize=(7, 5))
    sns.countplot(data=df, x="IsCanceled")
    plt.title("Booking Cancellation Distribution")
    plt.xlabel("Cancellation Status")
    plt.ylabel("Number of Bookings")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "cancellations.png")
    plt.close()

    plt.figure(figsize=(10, 6))
    sns.histplot(df["ADR"].dropna(), bins=50)
    plt.title("ADR Distribution")
    plt.xlabel("Average Daily Rate")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "adr_distribution.png")
    plt.close()

    plt.figure(figsize=(10, 6))
    sns.histplot(df["LeadTime"].dropna(), bins=50)
    plt.title("Lead Time Distribution")
    plt.xlabel("Days Before Arrival")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "lead_time.png")
    plt.close()

    plt.figure(figsize=(16, 12))
    correlation = df.select_dtypes(include="number").corr()
    sns.heatmap(correlation, cmap="coolwarm", center=0)
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "correlation.png")
    plt.close()

    print("\nEDA completed successfully")
    print("Graphs saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    run_eda()