"""Preprocessing and leakage audit for Task C (City Hotel H2 clustering).

Only pre-arrival booking attributes are used. Targets (IsCanceled, ADR) and
post-booking outcome columns never enter preprocessing or model fitting.

Raw columns (CLUSTERING_FEATURES) are kept for cluster profiling. The model
matrix uses a smaller, clipped subset: rare history flags turn into extreme
z-scores after scaling and otherwise dominate distance-based clustering.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

RANDOM_STATE = 42

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = ROOT_DIR / "config.yaml"
DEFAULT_CLEANED_DATA_PATH = ROOT_DIR / "data" / "processed" / "H2_cleaned.csv"

# Raw columns: loaded, audited and summarised in the cluster profiles.
NUMERIC_FEATURES: list[str] = [
    "LeadTime", "StaysInWeekendNights", "StaysInWeekNights", "Adults",
    "Children", "Babies", "IsRepeatedGuest", "PreviousCancellations",
    "PreviousBookingsNotCanceled", "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests",
]
CATEGORICAL_FEATURES: list[str] = [
    "MarketSegment", "DepositType", "CustomerType", "Meal", "DistributionChannel",
]
CLUSTERING_FEATURES: list[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Columns that define the clusters.
MODEL_NUMERIC: list[str] = [
    "LeadTime", "StaysInWeekendNights", "StaysInWeekNights", "Adults",
    "Children", "Babies", "TotalOfSpecialRequests",
]
MODEL_CATEGORICAL: list[str] = ["MarketSegment", "DepositType", "CustomerType"]
ENGINEERED_NUMERIC: list[str] = [
    "LogLeadTime", "LogTotalNights", "Adults", "HasKids", "SpecialRequests",
]
CATEGORICAL_WEIGHT = 0.5      # stops one-hot columns outweighing numeric behaviour
RARE_CATEGORY_SHARE = 0.02    # rarer levels are grouped together

FEATURES = CLUSTERING_FEATURES
SEED = RANDOM_STATE

EXCLUDED_LEAKY_COLUMNS: set[str] = {
    "IsCanceled", "ADR", "ReservationStatus", "ReservationStatusDate",
    "AssignedRoomType", "BookingChanges", "DaysInWaitingList",
}
POST_HOC_COLUMNS: list[str] = ["IsCanceled", "ADR"]


def resolve_cleaned_data_path(config_path: Path | None = None) -> Path:
    """Resolve the cleaned H2 path from config.yaml (data.cleaned_path)."""
    cfg_path = config_path or DEFAULT_CONFIG_PATH
    if cfg_path.exists():
        import yaml

        with cfg_path.open("r", encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh) or {}
        cleaned = (cfg.get("data") or {}).get("cleaned_path")
        if cleaned:
            path = Path(cleaned)
            return path if path.is_absolute() else ROOT_DIR / path
    return DEFAULT_CLEANED_DATA_PATH


def audit_no_leakage(columns: Iterable[str]) -> None:
    """Fail if a target, outcome or post-booking column is used for clustering."""
    found = sorted(set(columns) & EXCLUDED_LEAKY_COLUMNS)
    if found:
        raise ValueError(f"Leakage detected: forbidden clustering inputs: {found}")


def load_h2_cleaned(data_path: Path | str | None = None) -> pd.DataFrame:
    """Load the cleaned City Hotel (H2) dataset. H1 is never read."""
    path = Path(data_path) if data_path is not None else resolve_cleaned_data_path()
    if not path.exists():
        raise FileNotFoundError(
            f"Cleaned H2 dataset not found at '{path}'. "
            "Run 'python main.py preprocess' first."
        )
    df = pd.read_csv(path)
    missing = [c for c in CLUSTERING_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Missing clustering columns in '{path}': {missing}")
    # Skip non-data rows, such as a repeated header line.
    booked = pd.to_numeric(df["LeadTime"], errors="coerce").notna()
    if not booked.all():
        print(f"[Warning] Skipped {(~booked).sum()} non-data row(s) in {path.name}.")
    return df[booked].reset_index(drop=True)


def extract_clustering_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract and sanitise the raw pre-arrival columns."""
    audit_no_leakage(CLUSTERING_FEATURES)
    features = df[CLUSTERING_FEATURES].copy()
    for col in NUMERIC_FEATURES:
        values = pd.to_numeric(features[col], errors="coerce").astype(float)
        features[col] = values.replace([np.inf, -np.inf], np.nan)
    for col in CATEGORICAL_FEATURES:
        series = features[col].astype("object")
        present = series.notna()
        cleaned = series[present].astype(str).str.strip()
        series.loc[present] = cleaned.replace({"": np.nan, "nan": np.nan, "None": np.nan})
        features[col] = series
    return features


make_clustering_table = extract_clustering_features


def engineer_numeric(X: pd.DataFrame) -> np.ndarray:
    """Log lead time, merge weekend+week nights into one stay length, cap tails."""
    kids = (X["Children"].fillna(0) + X["Babies"].fillna(0)) > 0
    nights = (X["StaysInWeekendNights"].fillna(0) + X["StaysInWeekNights"].fillna(0)).clip(1, 14)
    return np.column_stack([
        np.log1p(X["LeadTime"].clip(lower=0)),
        np.log1p(nights),
        X["Adults"].clip(1, 3),
        kids.astype(float),
        X["TotalOfSpecialRequests"].clip(upper=3),
    ])


def engineered_names(transformer, input_names) -> list[str]:
    return ENGINEERED_NUMERIC


def build_clustering_preprocessor() -> ColumnTransformer:
    """Scaled numeric behaviour plus down-weighted compact one-hot categories."""
    audit_no_leakage(MODEL_NUMERIC + MODEL_CATEGORICAL)
    numeric = Pipeline([
        ("engineer", FunctionTransformer(engineer_numeric, feature_names_out=engineered_names)),
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                  min_frequency=RARE_CATEGORY_SHARE,
                                  sparse_output=False)),
    ])
    return ColumnTransformer(
        [("num", numeric, MODEL_NUMERIC), ("cat", categorical, MODEL_CATEGORICAL)],
        transformer_weights={"cat": CATEGORICAL_WEIGHT},
        sparse_threshold=0.0,
    )


def fit_transform_clustering_data(
    df: pd.DataFrame,
) -> tuple[np.ndarray, ColumnTransformer, list[str], pd.DataFrame]:
    """Fit the preprocessor and return (matrix, preprocessor, names, raw features)."""
    X_df = extract_clustering_features(df)
    preprocessor = build_clustering_preprocessor()
    X = np.asarray(preprocessor.fit_transform(X_df), dtype=np.float64)
    if not np.isfinite(X).all():
        raise ValueError("Non-finite values found after clustering preprocessing.")
    names = [str(n) for n in preprocessor.get_feature_names_out()]
    return X, preprocessor, names, X_df


def save_preprocessor(preprocessor: ColumnTransformer, path: Path | str) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, out)
    return out


def load_preprocessor(path: Path | str) -> ColumnTransformer:
    return joblib.load(Path(path))