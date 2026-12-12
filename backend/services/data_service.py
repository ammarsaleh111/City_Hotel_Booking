from functools import lru_cache
from pathlib import Path

import pandas as pd

from src.data.loader import DATA_PATH, load_data
from src.data.schema import SOURCE_COLUMNS

ROOT = Path(__file__).resolve().parents[2]
TARGETS = {"ADR", "IsCanceled"}


@lru_cache(maxsize=1)
def read_dataset_summary(modified_ns: int, size: int) -> dict:
    data = load_data()
    if data.empty or list(data.columns) != SOURCE_COLUMNS:
        raise ValueError("Missing H2 records or unexpected columns")
    years = pd.to_numeric(data["ArrivalDateYear"], errors="coerce").dropna()
    cancellations = pd.to_numeric(data["IsCanceled"], errors="coerce")
    cancellations = cancellations[cancellations.isin([0, 1])]
    return {
        "total_records": len(data),
        "total_columns": len(data.columns),
        "feature_count": len(set(data.columns) - TARGETS),
        "arrival_year_start": int(years.min()) if not years.empty else None,
        "arrival_year_end": int(years.max()) if not years.empty else None,
        "cancellation_rate": float(cancellations.mean()) if not cancellations.empty else None,
    }


def dataset_summary() -> dict:
    info = {
        "name": "City Hotel H2",
        "source": str(DATA_PATH.relative_to(ROOT)),
        "total_records": None,
        "total_columns": None,
        "feature_count": None,
        "arrival_year_start": None,
        "arrival_year_end": None,
        "cancellation_rate": None,
        "message": None,
    }
    try:
        stats = DATA_PATH.stat()
        info.update(read_dataset_summary(stats.st_mtime_ns, stats.st_size))
    except (OSError, ValueError):
        info["message"] = f"Not available. Check the dataset at {info['source']}."
    return info
