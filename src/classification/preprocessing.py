
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from src.data.feature_engineering import add_features
from src.data.prepare_data import clean_dataframe

SEED = 382
TARGET = "IsCanceled"
NUMERIC_FEATURES = [
    "LeadTime", "ArrivalDateYear", "ArrivalDateWeekNumber",
    "ArrivalDateDayOfMonth", "StaysInWeekendNights", "StaysInWeekNights",
    "Adults", "Children", "Babies", "IsRepeatedGuest",
    "PreviousCancellations", "PreviousBookingsNotCanceled",
    "TotalStayNights", "TotalGuests",
]

CATEGORICAL_FEATURES = [
    "ArrivalDateMonth", "Meal", "Country", "MarketSegment",
    "DistributionChannel", "ReservedRoomType", "DepositType",
    "CustomerType", "Agent",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
LOG_NUMERIC_FEATURES = [
    "LogLeadTime", "LogPreviousCancellations", "LogPreviousBookings",
]
ENHANCED_NUMERIC_FEATURES = [
    "HasChildren", "HasBabies", "IsFamily", "IsSoloTraveler",
    "TotalPreviousBookings", "PreviousCancellationRate", *LOG_NUMERIC_FEATURES,
    "WeekendRatio", "HasAgent", "ArrivalMonthSin", "ArrivalMonthCos",
]
FEATURE_VIEW_ADDITIONS = {
    "baseline": (),
    "enhanced": tuple(ENHANCED_NUMERIC_FEATURES),
    "log": tuple(LOG_NUMERIC_FEATURES),
}


@dataclass
class ClassificationData:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    groups_train: np.ndarray
    preprocessor: ColumnTransformer


def make_classification_table(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Normalize data and engineer only booking-time features; fit nothing."""
    df = clean_dataframe(raw_df).copy()
    y = pd.to_numeric(df[TARGET], errors="coerce")
    if not y.notna().all() or not y.isin([0, 1]).all():
        raise ValueError("IsCanceled must contain only nonmissing 0 and 1 labels")
    df[TARGET] = y.astype(int)

    #total nights
    df["TotalStayNights"] = (
        df["StaysInWeekendNights"] + df["StaysInWeekNights"]
    )
    #total guests
    df["TotalGuests"] = (
        df["Adults"] + df["Children"] + df["Babies"]
    )

    for col in NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
        df[col] = df[col].replace([np.inf, -np.inf], np.nan)
    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype(object).where(df[col].notna(), np.nan)
    return df


def build_classification_preprocessor(
    additional_numeric_features: tuple[str, ...] = (),
) -> ColumnTransformer:
    """An UNFITTED, CV-safe transformer for mixed booking-time features."""
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        #dont understand it percisly 
        ("encoder", OneHotEncoder(handle_unknown="ignore", min_frequency=0.005)),
    ])
    return ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES + list(additional_numeric_features)),
        ("categorical", categorical, CATEGORICAL_FEATURES),
    ], remainder="drop")


def build_classification_pipeline(model, feature_view: str = "baseline") -> Pipeline:
    """Build the CV-safe classifier with its requested deterministic feature view."""
    if feature_view not in FEATURE_VIEW_ADDITIONS:
        raise ValueError(f"Unknown classification feature view: {feature_view}")
    additional_features = FEATURE_VIEW_ADDITIONS[feature_view]
    steps = []
    if feature_view != "baseline":
        steps.append((
            "feature_engineering",
            FunctionTransformer(add_features, validate=False),
        ))
    steps.extend([
        ("preprocessor", build_classification_preprocessor(additional_features)),
        ("model", model),
    ])
    return Pipeline(steps)


def predictor_groups(X: pd.DataFrame) -> np.ndarray:
    """Identical predictor profiles share a group (ADR/outcome never hashed)."""
    return pd.util.hash_pandas_object(X, index=False).to_numpy()


def prepare_classification_data(
    raw_df: pd.DataFrame, *, random_state: int = SEED
) -> ClassificationData:
    """Approximate stratified 80/20 holdout with no repeated input profiles across splits."""
    df = make_classification_table(raw_df)
    X = df[FEATURES].reset_index(drop=True)
    y = df[TARGET].reset_index(drop=True)
    groups = predictor_groups(X)

    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=random_state)
    train_idx, test_idx = next(splitter.split(X, y, groups=groups))
    if y.iloc[train_idx].nunique() < 2 or y.iloc[test_idx].nunique() < 2:
        raise ValueError("Train and test each need both classes; inspect grouping")

    return ClassificationData(
        X_train=X.iloc[train_idx].copy(),
        X_test=X.iloc[test_idx].copy(),
        y_train=y.iloc[train_idx].copy(),
        y_test=y.iloc[test_idx].copy(),
        groups_train=groups[train_idx],
        preprocessor=build_classification_preprocessor(),
    )
