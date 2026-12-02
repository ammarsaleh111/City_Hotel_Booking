"""Unsupervised, booking-time segmentation features for City Hotel (H2).

Never use IsCanceled, ADR, ReservationStatus or ReservationStatusDate as
clustering INPUTS. The fitted transformer uses only booking characteristics.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.data.prepare_data import clean_dataframe

SEED = 382
LOG_NUMERIC = ["LeadTime", "PreviousCancellations"]
OTHER_NUMERIC = ["TotalStayNights", "TotalGuests"]
CATEGORICAL = [
    "ArrivalDateMonth", "MarketSegment", "DistributionChannel",
    "ReservedRoomType", "DepositType", "CustomerType", "Meal",
]
FEATURES = LOG_NUMERIC + OTHER_NUMERIC + CATEGORICAL


def make_clustering_table(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Prepare unsupervised features; do not use target/outcome variables."""
    df = clean_dataframe(raw_df).copy()
    df["TotalStayNights"] = (
        df["StaysInWeekendNights"] + df["StaysInWeekNights"]
    )
    # Keep missing guests missing rather than silently assuming zero.
    df["TotalGuests"] = (
        df["Adults"] + df["Children"] + df["Babies"]
    )
    for col in LOG_NUMERIC + OTHER_NUMERIC:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
        df[col] = df[col].replace([np.inf, -np.inf], np.nan)
    if (df[LOG_NUMERIC + OTHER_NUMERIC] < 0).any().any():
        raise ValueError("Negative count/lead-time values: investigate source data")
    for col in CATEGORICAL:
        df[col] = df[col].astype(object).where(df[col].notna(), np.nan)
    return df[FEATURES]


def build_clustering_preprocessor() -> ColumnTransformer:
    """Dense feature representation for KMeans, Agglomerative and GMM.

    log1p reduces skew in lead time and prior cancellations; every numeric
    value is then standardized. One-hot categorical features encode labels
    without inventing numerical order. Categorical groups can affect distance
    strongly; profiles must be interpreted and sensitivity checked.
    """
    log_features = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("log1p", FunctionTransformer(np.log1p, validate=False)),
        ("scaler", StandardScaler()),
    ])
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore", min_frequency=0.01, sparse_output=False
        )),
    ])
    return ColumnTransformer([
        ("skew_numeric", log_features, LOG_NUMERIC),
        ("numeric", numeric, OTHER_NUMERIC),
        ("categorical", categorical, CATEGORICAL),
    ], remainder="drop", sparse_threshold=0)
