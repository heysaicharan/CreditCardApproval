"""
src/train_champion.py

Fast production-path retraining of the champion model (Random Forest), using the
best hyperparameters already discovered via the full grid search in
train_models.py. Used by build_assets.py so a full production build doesn't have
to re-run GridSearchCV across all four candidate algorithms every time.

To re-explore hyperparameters or challenger algorithms, run train_models.py directly.
"""

import logging
import os

import joblib
from sklearn.ensemble import RandomForestClassifier

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

# Best hyperparameters identified during GridSearchCV in train_models.py
CHAMPION_PARAMS = {
    "n_estimators": 400,
    "max_depth": 12,
    "min_samples_leaf": 5,
    "class_weight": "balanced",
    "random_state": 42,
    "n_jobs": -1,
}


def fit_champion(X_train, y_train) -> RandomForestClassifier:
    logger.info("Fitting champion Random Forest on training data...")
    model = RandomForestClassifier(**CHAMPION_PARAMS)
    model.fit(X_train, y_train)
    return model


def fit_and_save_champion(X_train, y_train) -> str:
    os.makedirs(MODELS_DIR, exist_ok=True)
    model = fit_champion(X_train, y_train)
    out_path = os.path.join(MODELS_DIR, "best_model.joblib")
    joblib.dump(model, out_path)
    logger.info("Production model successfully saved to %s", out_path)
    return out_path
