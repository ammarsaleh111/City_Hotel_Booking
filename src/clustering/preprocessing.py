"""Preprocessing and leakage audit for Task C (City Hotel H2 clustering).

Only pre-arrival booking characteristics are included in the clustering matrix.
Supervised targets (IsCanceled, ADR) and post-booking/outcome columns are
strictly excluded from preprocessing and model fitting.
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
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = ROOT_DIR / "config.yaml"
DEFAULT_CLEANED_DATA_PATH = ROOT_DIR / "data" / "processed" / "H2_cleaned.csv"

NUMERIC_FEATURES: list[str] = [
    "LeadTime",
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "Adults",
    "Children",
    "Babies",
    "IsRepeatedGuest",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled",
    "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests",
]

CATEGORICAL_FEATURES: list[str] = [
    "MarketSegment",
    "DepositType",
    "CustomerType",
    "Meal",
    "DistributionChannel",
]

CLUSTERING_FEATURES: list[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES
FEATURES: list[str] = CLUSTERING_FEATURES
SEED: int = RANDOM_STATE

EXCLUDED_LEAKY_COLUMNS: set[str] = {
    "IsCanceled",
    "ADR",
    "ReservationStatus",
    "ReservationStatusDate",
    "AssignedRoomType",
    "BookingChanges",
    "DaysInWaitingList",
}

POST_HOC_COLUMNS: list[str] = ["IsCanceled", "ADR"]


def resolve_cleaned_data_path(config_path: Path | None = None) -> Path:
    """Resolve data/processed/H2_cleaned.csv from config.yaml when available."""
    cfg_path = config_path or DEFAULT_CONFIG_PATH
    if cfg_path.exists():
        try:
            import yaml

            with cfg_path.open("r", encoding="utf-8") as fh:
                cfg = yaml.safe_load(fh) or {}
            cleaned_rel = cfg.get("data", {}).get("cleaned_path")
            if cleaned_rel:
                candidate = Path(cleaned_rel)
                return candidate if candidate.is_absolute() else ROOT_DIR / candidate
        except Exception:
            pass
    return DEFAULT_CLEANED_DATA_PATH


def audit_no_leakage(columns: Iterable[str]) -> None:
    """Ensure no target, outcome, or post-booking columns enter clustering."""
    found = sorted(set(columns).intersection(EXCLUDED_LEAKY_COLUMNS))
    if found:
        raise ValueError(
            f"Leakage detected: forbidden columns in clustering inputs: {found}"
        )


def load_h2_cleaned(data_path: Path | str | None = None) -> pd.DataFrame:
    """Load the cleaned City Hotel (H2) dataset."""
    path = Path(data_path) if data_path is not None else resolve_cleaned_data_path()
    if not path.exists():
        raise FileNotFoundError(
            f"Cleaned H2 dataset not found at '{path}'. "
            "Run 'python main.py preprocess' first."
        )
    df = pd.read_csv(path)
    missing = [col for col in CLUSTERING_FEATURES if col not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required clustering columns in '{path}': {missing}"
        )
    return df


def extract_clustering_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract and sanitize pre-arrival clustering inputs only."""
    audit_no_leakage(CLUSTERING_FEATURES)
    features = df[CLUSTERING_FEATURES].copy()

    for col in NUMERIC_FEATURES:
        features[col] = pd.to_numeric(features[col], errors="coerce").astype(float)
        features[col] = features[col].replace([np.inf, -np.inf], np.nan)

    for col in CATEGORICAL_FEATURES:
        series = features[col].astype("object")
        non_null = series.notna()
        cleaned = series[non_null].astype(str).str.strip()
        series.loc[non_null] = cleaned.replace({"": np.nan, "nan": np.nan, "None": np.nan})
        features[col] = series

    return features


def build_clustering_preprocessor() -> ColumnTransformer:
    """Build dense numeric-scaled and one-hot-encoded preprocessing pipeline."""
    audit_no_leakage(CLUSTERING_FEATURES)

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )

SEED = RANDOM_STATE
FEATURES = CLUSTERING_FEATURES


def make_clustering_table(df: pd.DataFrame) -> pd.DataFrame:
    """Alias for extract_clustering_features."""
    return extract_clustering_features(df)

def fit_transform_clustering_data(
    df: pd.DataFrame,
) -> tuple[np.ndarray, ColumnTransformer, list[str], pd.DataFrame]:
    """Fit preprocessor on H2 pre-arrival features and return a dense float matrix."""
    X_df = extract_clustering_features(df)
    preprocessor = build_clustering_preprocessor()
    X_matrix = np.asarray(preprocessor.fit_transform(X_df), dtype=np.float64)

    if not np.isfinite(X_matrix).all():
        raise ValueError("Non-finite values found after clustering preprocessing.")

    feature_names = [str(name) for name in preprocessor.get_feature_names_out()]
    return X_matrix, preprocessor, feature_names, X_df


def save_preprocessor(preprocessor: ColumnTransformer, path: Path | str) -> Path:
    """Persist fitted clustering preprocessor with joblib."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, out_path)
    return out_path


def load_preprocessor(path: Path | str) -> ColumnTransformer:
    """Load a persisted clustering preprocessor."""
    return joblib.load(Path(path))