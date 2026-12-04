from pathlib import Path
import pandas as pd
from src.data.schema import SOURCE_COLUMNS


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "H2.csv"


def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {DATA_PATH}\n"
            "Place H2.csv inside data/raw/."
        )

    df = pd.read_csv(
        DATA_PATH,
        header=None,
        dtype="string",
        keep_default_na=False,
        skipinitialspace=True,
    )

    if df.shape[1] != len(SOURCE_COLUMNS):
        raise ValueError(f"Expected {len(SOURCE_COLUMNS)} H2 columns, got {df.shape[1]}")
    if df.iloc[0].str.strip().tolist() == SOURCE_COLUMNS:
        df = df.iloc[1:]
    df.columns = SOURCE_COLUMNS
    return df.reset_index(drop=True)


if __name__ == "__main__":
    df = load_data()
