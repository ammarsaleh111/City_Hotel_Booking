
"""Preprocessing for City Hotel ADR regression."""

from dataclasses import dataclass

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data.prepare_data import clean_dataframe



TARGET = "ADR"
SEED = 382

# Use the feature definitions already available in schema.py.
NUMERIC_FEATURES = [
    "LeadTime",
    "ArrivalDateYear",
    "ArrivalDateWeekNumber",
    "ArrivalDateDayOfMonth",
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "Adults",
    "Children",
    "Babies",
    "IsRepeatedGuest",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled",
]

CATEGORICAL_FEATURES = [
    "ArrivalDateMonth",
    "Meal",
    "Country",
    "MarketSegment",
    "DistributionChannel",
    "ReservedRoomType",
    "DepositType",
    "Agent",
    "Company",
    "CustomerType",
]


FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


# --------------------------------------------------
# Regression data container
# --------------------------------------------------

@dataclass
class RegressionData:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    preprocessor: ColumnTransformer
    exclusions: dict[str, int]


# --------------------------------------------------
# Data preparation
# --------------------------------------------------

def make_regression_table(
    raw_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """
    Clean the complete dataset using prepare_data.py,
    remove zero-night bookings, and select regression columns.
    """

    # Apply the existing shared cleaning rules.
    df = clean_dataframe(raw_df)

    original_rows = len(df)

    # Remove bookings without an overnight stay.
    total_nights = (
        df["StaysInWeekendNights"]
        + df["StaysInWeekNights"]
    )

    zero_nights = total_nights.eq(0)
    excluded_zero_nights = int(zero_nights.sum())

    df = df.loc[~zero_nights].copy()

    # Keep only the selected regression features and target.
    # All other original dataset columns are discarded here.
    df = df[FEATURES + [TARGET]].copy()

    exclusions = {
        "original_rows": original_rows,
        "zero_night_rows": excluded_zero_nights,
        "retained_rows": len(df),
    }

    return df, exclusions


# --------------------------------------------------
# Preprocessing pipeline
# --------------------------------------------------

def build_regression_preprocessor() -> ColumnTransformer:
    """
    Build numerical and categorical preprocessing pipelines.
    The transformer remains unfitted until model training.
    """

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="constant",
                fill_value="Unknown",
            ),
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                min_frequency=0.005,
            ),
        ),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_pipeline,
                NUMERIC_FEATURES,
            ),
            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )

    return preprocessor


# --------------------------------------------------
# Train / test split
# --------------------------------------------------

def prepare_regression_data(
    raw_df: pd.DataFrame,
    test_size: float = 0.20,
    random_state: int = SEED,
) -> RegressionData:
    """
    Prepare regression data and create a grouped
    train/test split to prevent duplicate profiles
    from appearing in both sets.
    """

    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")

    df, exclusions = make_regression_table(raw_df)

    X = df[FEATURES].reset_index(drop=True)
    y = df[TARGET].astype(float).reset_index(drop=True)

    # Group identical predictor profiles together.
    profiles = X.astype("string").fillna("<MISSING>")

    groups = pd.util.hash_pandas_object(
        profiles,
        index=False,
    ).to_numpy()

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=test_size,
        random_state=random_state,
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups=groups)
    )

    return RegressionData(
        X_train=X.iloc[train_idx].copy(),
        X_test=X.iloc[test_idx].copy(),
        y_train=y.iloc[train_idx].copy(),
        y_test=y.iloc[test_idx].copy(),
        preprocessor=build_regression_preprocessor(),
        exclusions=exclusions,
    )
