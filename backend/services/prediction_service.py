import logging
from dataclasses import dataclass
from math import isfinite

import joblib
import pandas as pd
from fastapi import HTTPException
from sklearn.utils.validation import check_is_fitted

from backend.schemas import Booking, ClassificationBooking, FIELD_LABELS
from src.classification.preprocessing import FEATURES as CLASSIFICATION_FEATURES
from src.classification.preprocessing import make_classification_table
from src.data.schema import SOURCE_COLUMNS
from src.regression.preprocessing import FEATURES as REGRESSION_FEATURES
from src.regression.preprocessing import make_regression_table

from .data_service import ROOT

logger = logging.getLogger(__name__)
ARTIFACTS = {
    "regression": "adr_best_pipeline.joblib",
    "classification": "classification_best_pipeline.joblib",
}
PCA_ARTIFACTS = {
    "regression": "adr_pca_pipeline.joblib",
    "classification": "classification_pca_pipeline.joblib",
}
SCHEMAS = {"regression": Booking, "classification": ClassificationBooking}
FEATURES = {"regression": REGRESSION_FEATURES, "classification": CLASSIFICATION_FEATURES}
MODEL_NAMES = {
    "RandomForestRegressor": "Random Forest",
    "RandomForestClassifier": "Random Forest",
    "XGBClassifier": "XGBoost",
    "XGBRegressor": "XGBoost",
    "CatBoostClassifier": "CatBoost",
    "LogisticRegression": "Logistic Regression",
}


@dataclass
class SavedPipeline:
    artifact: str
    pipeline: object | None = None
    name: str | None = None
    message: str | None = None

    def status(self, task: str) -> dict:
        schema = SCHEMAS[task].model_json_schema()
        return {
            "available": self.pipeline is not None,
            "artifact": self.artifact,
            "model": self.name,
            "message": self.message,
            "fields": [
                {
                    "name": name,
                    "label": FIELD_LABELS[name],
                    "required": name in schema["required"],
                    **rules.get("anyOf", [rules])[0],
                }
                for name, rules in schema["properties"].items()
            ],
        }


def load_pipelines() -> dict[str, SavedPipeline]:
    return {task: load_pipeline(task, filename) for task, filename in ARTIFACTS.items()}


def load_pca_pipelines() -> dict[str, SavedPipeline]:
    return {
        task: load_pca_pipeline(task, filename)
        for task, filename in PCA_ARTIFACTS.items()
    }


def load_pipeline(task: str, filename: str) -> SavedPipeline:
    relative_path = f"artifacts/{filename}"
    path = ROOT / relative_path
    try:
        pipeline = joblib.load(path)
        check_is_fitted(pipeline)
        columns = list(pipeline.feature_names_in_)
        if len(columns) != len(FEATURES[task]) or set(columns) != set(FEATURES[task]):
            return SavedPipeline(relative_path, message=f"{relative_path} has unexpected input features.")
        estimator = type(pipeline.named_steps["model"]).__name__
        return SavedPipeline(relative_path, pipeline, MODEL_NAMES.get(estimator, estimator))
    except FileNotFoundError:
        return SavedPipeline(relative_path, message=f"Missing fitted model artifact {relative_path}.")
    except Exception:
        logger.exception("Unable to load trusted pipeline %s", path)
        return SavedPipeline(
            relative_path,
            message=f"Unable to load {relative_path}. Check the fitted pipeline and its package versions.",
        )


def load_pca_pipeline(task: str, filename: str) -> SavedPipeline:
    relative_path = f"artifacts/{filename}"
    path = ROOT / relative_path
    try:
        pipeline = joblib.load(path)
        check_is_fitted(pipeline)
        required_steps = {"preprocessor", "reduce", "model"}
        if not required_steps.issubset(pipeline.named_steps):
            return SavedPipeline(
                relative_path,
                message=f"{relative_path} must contain fitted preprocessing, PCA, and model steps.",
            )
        for step_name in required_steps:
            check_is_fitted(pipeline.named_steps[step_name])
        columns = list(pipeline.feature_names_in_)
        if len(columns) != len(FEATURES[task]) or set(columns) != set(FEATURES[task]):
            return SavedPipeline(
                relative_path,
                message=f"{relative_path} has unexpected input features.",
            )
        estimator = type(pipeline.named_steps["model"]).__name__
        return SavedPipeline(relative_path, pipeline, MODEL_NAMES.get(estimator, estimator))
    except FileNotFoundError:
        return SavedPipeline(relative_path, message=f"Missing fitted model artifact {relative_path}.")
    except Exception:
        logger.exception("Unable to load trusted PCA pipeline %s", path)
        return SavedPipeline(
            relative_path,
            message=f"Unable to load {relative_path}. Check the fitted pipeline and its package versions.",
        )


def input_frame(task: str, booking: Booking, columns) -> pd.DataFrame:
    # The source helpers require a full H2 row and a valid label. This
    # placeholder only passes their row checks and never enters the fitted pipeline.
    target = "ADR" if task == "regression" else "IsCanceled"
    raw = pd.DataFrame([{**booking.model_dump(), target: 0}], columns=SOURCE_COLUMNS)
    if task == "regression":
        prepared, _ = make_regression_table(raw)
    else:
        # DepositType stays missing because booking-time provenance is unverified.
        prepared = make_classification_table(raw)
    return prepared.loc[:, list(columns)]


def predict(task: str, saved: SavedPipeline, booking: Booking) -> dict:
    pipeline = saved.pipeline
    if pipeline is None:
        raise HTTPException(status_code=503, detail=saved.message)
    try:
        features = input_frame(task, booking, pipeline.feature_names_in_)
        value = pipeline.predict(features)[0]
        if task == "regression":
            adr = float(value)
            if not isfinite(adr):
                raise ValueError("Non-finite ADR")
            return {"model": saved.name, "adr": adr}

        if value not in (0, 1):
            raise ValueError("Unexpected cancellation class")
        probability = None
        if callable(getattr(pipeline, "predict_proba", None)):
            classes = list(pipeline.classes_)
            if 1 in classes:
                probability = float(pipeline.predict_proba(features)[0][classes.index(1)])
                if not 0 <= probability <= 1:
                    raise ValueError("Invalid cancellation probability")
        return {"model": saved.name, "canceled": bool(value), "cancellation_probability": probability}
    except Exception as exc:
        logger.exception("%s prediction failed", task)
        raise HTTPException(
            status_code=500,
            detail="The saved model could not process this booking. Check the input or try again.",
        ) from exc
