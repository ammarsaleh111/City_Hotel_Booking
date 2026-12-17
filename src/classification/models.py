
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

from src.classification.preprocessing import SEED


def build_baseline_models(seed: int = SEED) -> dict[str, BaseEstimator]:
 
    models = {

        # 1. Logistic Regression
        "logistic_regression": LogisticRegression(
            # Previous: C=1.0, class_weight=None.
            C=10.0,
            max_iter=1500,
            solver="lbfgs",
            class_weight="balanced",
            random_state=seed,
        ),

        # 2. Random Forest
        "random_forest": RandomForestClassifier(
            # Previous: n_estimators=150, max_depth=None, min_samples_split=2,
            # min_samples_leaf=2, max_features="sqrt", class_weight=None.
            n_estimators=90,
            max_depth=16,
            min_samples_split=2,
            min_samples_leaf=1,
            max_features=0.45,
            class_weight="balanced",
            random_state=seed,
            n_jobs=1,
        ),

        # 3. XGBoost
        "xgboost": XGBClassifier(
            # Previous: n_estimators=300, max_depth=5, learning_rate=0.05.
            n_estimators=220,
            max_depth=9,
            learning_rate=0.12,
            min_child_weight=3,
            reg_lambda=2,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            random_state=seed,
            n_jobs=1,
        ),
         "catboost": CatBoostClassifier(
            iterations=300,
            depth=6,
            learning_rate=0.05,
            loss_function="Logloss",
            verbose=False,
            random_seed=seed,
            thread_count=1,
            allow_writing_files=False,
        ),
    }

    return models
