"""
src/data_preprocessing.py

Milestone 2: Preprocessing and Pipeline Serialization

Activity 2.1: Feature Engineering and Selection
Activity 2.2: Build Scikit-learn ColumnTransformer Pipeline
Activity 2.3: Data Splitting and Preprocessor Serialization
"""

import logging
import os

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

NUMERICAL_FEATURES = ["AMT_INCOME_TOTAL", "AGE", "YEARS_EMPLOYED", "CNT_CHILDREN", "CNT_FAM_MEMBERS"]
CATEGORICAL_FEATURES = [
    "CODE_GENDER", "FLAG_OWN_CAR", "FLAG_OWN_REALTY", "NAME_INCOME_TYPE",
    "NAME_EDUCATION_TYPE", "NAME_FAMILY_STATUS", "NAME_HOUSING_TYPE", "OCCUPATION_TYPE",
]
PASSTHROUGH_FEATURES = ["FLAG_WORK_PHONE", "FLAG_PHONE", "FLAG_EMAIL", "IS_UNEMPLOYED"]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Activity 2.1: converts raw dataset columns into model-ready features."""
    df = df.copy()

    # Age: convert the negative days field DAYS_BIRTH to positive age in years
    df["AGE"] = (-df["DAYS_BIRTH"] / 365.25).round(1)

    # Years Employed: DAYS_EMPLOYED has an anomalous positive sentinel (365243)
    # for pensioners/unemployed applicants -> treat as 0 years employed and flag it
    df["IS_UNEMPLOYED"] = (df["DAYS_EMPLOYED"] > 0).astype(int)
    years_employed = -df["DAYS_EMPLOYED"] / 365.25
    years_employed[df["IS_UNEMPLOYED"] == 1] = 0
    df["YEARS_EMPLOYED"] = years_employed.round(1)

    # Feature Dropping: drop variables with zero variance or identifier leakage
    drop_cols = [c for c in ["ID", "FLAG_MOBIL", "DAYS_BIRTH", "DAYS_EMPLOYED"] if c in df.columns]
    df = df.drop(columns=drop_cols)

    return df


def build_preprocessor() -> ColumnTransformer:
    """Activity 2.2: Imputation & encoding configurations."""
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipeline, NUMERICAL_FEATURES),
            ("cat", cat_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="passthrough",  # keeps pre-formatted binary indicators (FLAG_WORK_PHONE etc.) untouched
    )
    return preprocessor


def _get_output_feature_names(preprocessor: ColumnTransformer) -> list:
    cat_encoder = preprocessor.named_transformers_["cat"].named_steps["onehot"]
    cat_names = list(cat_encoder.get_feature_names_out(CATEGORICAL_FEATURES))
    return NUMERICAL_FEATURES + cat_names + PASSTHROUGH_FEATURES


def split_and_fit_preprocessor(engineered_df: pd.DataFrame):
    """Activity 2.3: Stratified 80/20 split, fit preprocessor on train only, serialize outputs."""
    feature_cols = NUMERICAL_FEATURES + CATEGORICAL_FEATURES + PASSTHROUGH_FEATURES
    X = engineered_df[feature_cols]
    y = engineered_df["TARGET"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y,
    )

    preprocessor = build_preprocessor()

    # Fit preprocessor on train, transform both splits
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    all_feature_names = _get_output_feature_names(preprocessor)

    os.makedirs(MODELS_DIR, exist_ok=True)
    # Serialize the fitted pipeline and feature list
    joblib.dump(preprocessor, os.path.join(MODELS_DIR, "preprocessor.joblib"))
    joblib.dump(all_feature_names, os.path.join(MODELS_DIR, "feature_names.joblib"))

    logger.info("Train shape: %s | Test shape: %s", X_train_processed.shape, X_test_processed.shape)
    logger.info("Preprocessor and feature names saved to %s", MODELS_DIR)

    return X_train_processed, X_test_processed, y_train, y_test, all_feature_names


if __name__ == "__main__":
    from data_pipeline import load_and_merge_raw

    merged = load_and_merge_raw()
    engineered = engineer_features(merged)
    split_and_fit_preprocessor(engineered)
