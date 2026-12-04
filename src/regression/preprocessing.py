from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data.prepare_data import clean_dataframe

TARGET = "ADR"
SEED = 382

NUMERIC_FEATURES = [
    "LeadTime", "ArrivalDateYear", "ArrivalDateWeekNumber",
    "ArrivalDateDayOfMonth", "StaysInWeekendNights", "StaysInWeekNights",
    "Adults", "Children", "Babies", "IsRepeatedGuest",
    "PreviousCancellations", "PreviousBookingsNotCanceled",
    "TotalStayNights", "TotalGuests",
]
CATEGORICAL_FEATURES = [
    "ArrivalDateMonth", "Meal", "Country", "MarketSegment",
    "DistributionChannel", "ReservedRoomType", "CustomerType",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


@dataclass
class RegressionData:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    preprocessor: ColumnTransformer
    exclusions: dict[str, int]


def make_regression_table(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Apply deterministic cleaning/feature engineering; do NOT fit transformers."""
    df = clean_dataframe(raw_df).copy()
    original_rows = len(df)

    # ADR is the label, so missing or invalid labels cannot be supervised examples.
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    invalid_adr = df[TARGET].isna() | ~np.isfinite(df[TARGET]) | (df[TARGET] < 0)
    df = df.loc[~invalid_adr].copy()

    # Zero-night bookings have undefined daily room rate; in H2 ADR is 0 for them.
    nights = df["StaysInWeekendNights"] + df["StaysInWeekNights"]
    zero_nights = nights.eq(0)
    excluded_zero_nights = int(zero_nights.sum())
    df = df.loc[~zero_nights].copy()

    df["TotalStayNights"] = df["StaysInWeekendNights"] + df["StaysInWeekNights"]
    df["TotalGuests"] = df["Adults"] + df["Children"].fillna(0) + df["Babies"]

    # Keep numeric missing values as np.nan for SimpleImputer during model fitting.
    for col in NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype("object").where(df[col].notna(), np.nan)

    return df, {
        "original_rows": original_rows,
        "invalid_adr_rows": int(invalid_adr.sum()),
        "zero_night_rows": excluded_zero_nights,
        "retained_rows": len(df),
    }


def build_regression_preprocessor() -> ColumnTransformer:
    """Return an unfitted transformer: model training owns fitting."""
    numerical = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", min_frequency=0.005)),
    ])
    return ColumnTransformer([
        ("numerical", numerical, NUMERIC_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES),
    ], remainder="drop")


def prepare_regression_data(
    raw_df: pd.DataFrame,
    test_size: float = 0.20,
    random_state: int = SEED,
) -> RegressionData:
    """Keep identical feature profiles together, avoiding cross-split duplicates."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    df, exclusions = make_regression_table(raw_df)
    X = df[FEATURES].reset_index(drop=True)
    y = df[TARGET].astype(float).reset_index(drop=True)

    # Same predictor profile (even if ADR differs) always belongs to one split.
    groups = pd.util.hash_pandas_object(X.fillna("<MISSING>"), index=False)
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size,
                                 random_state=random_state)
    train_idx, test_idx = next(splitter.split(X, y, groups=groups))

    return RegressionData(
        X_train=X.iloc[train_idx].copy(),
        X_test=X.iloc[test_idx].copy(),
        y_train=y.iloc[train_idx].copy(),
        y_test=y.iloc[test_idx].copy(),
        preprocessor=build_regression_preprocessor(),
        exclusions=exclusions,
    )
