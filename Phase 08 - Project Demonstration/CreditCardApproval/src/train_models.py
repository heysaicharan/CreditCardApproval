"""
src/train_models.py

Milestone 3: Model Training, Tuning, and Selection

Activity 3.1: Model Training and Cross-Validation
Activity 3.2: Performance Metric Evaluation and Champion Selection
Activity 3.3: EDA & Model Comparison Plots Generation
"""

import logging
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                              precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

try:
    from xgboost import XGBClassifier
    _HAS_XGBOOST = True
except ImportError:
    _HAS_XGBOOST = False
    logging.getLogger(__name__).warning(
        "xgboost not installed - skipping the XGBoost candidate model. "
        "Install it (see requirements.txt) to include it in the comparison."
    )

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
PLOTS_DIR = os.path.join(os.path.dirname(__file__), "..", "static", "images", "plots")
PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")

# Handle the ~88% approved / 12% default imbalance
SCALE_POS_WEIGHT = 7.5

MODEL_GRID = {
    "Logistic Regression": (
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        {"C": [0.01, 0.1, 1, 10]},
    ),
    "Decision Tree": (
        DecisionTreeClassifier(class_weight="balanced", random_state=42),
        {"max_depth": [4, 6, 8, 10], "min_samples_leaf": [10, 20, 50]},
    ),
    "Random Forest": (
        RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=-1),
        {"n_estimators": [200, 400], "max_depth": [8, 12, None], "min_samples_leaf": [5, 10]},
    ),
}

if _HAS_XGBOOST:
    MODEL_GRID["XGBoost"] = (
        XGBClassifier(scale_pos_weight=SCALE_POS_WEIGHT, eval_metric="logloss",
                      random_state=42, n_jobs=-1),
        {"n_estimators": [200, 400], "max_depth": [3, 5, 7], "learning_rate": [0.05, 0.1]},
    )


def train_and_tune_models(X_train, y_train):
    """Activity 3.1: GridSearchCV with 3-fold stratified CV, optimizing ROC-AUC."""
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    fitted_models = {}

    for name, (estimator, param_grid) in MODEL_GRID.items():
        logger.info("Tuning %s ...", name)
        search = GridSearchCV(estimator, param_grid, scoring="roc_auc", cv=cv, n_jobs=-1)
        search.fit(X_train, y_train)
        fitted_models[name] = search.best_estimator_
        logger.info("%s best CV ROC-AUC: %.4f | best params: %s",
                    name, search.best_score_, search.best_params_)

    return fitted_models


def evaluate_models(fitted_models: dict, X_test, y_test) -> pd.DataFrame:
    """Activity 3.2: Compare the algorithms on the held-out test split."""
    rows = []
    predictions_cache = {}

    for name, model in fitted_models.items():
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        predictions_cache[name] = (y_pred, y_proba)

        rows.append({
            "Model Classifier": name,
            "Accuracy": accuracy_score(y_test, y_pred) * 100,
            "Precision": precision_score(y_test, y_pred, zero_division=0) * 100,
            "Recall": recall_score(y_test, y_pred, zero_division=0) * 100,
            "F1-Score": f1_score(y_test, y_pred, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, y_proba),
        })

    metrics_df = pd.DataFrame(rows).sort_values("F1-Score", ascending=False).reset_index(drop=True)
    return metrics_df, predictions_cache


def select_champion(metrics_df: pd.DataFrame, fitted_models: dict):
    """Champion Selection: highest F1-Score (tie-break: Accuracy, then ROC-AUC)."""
    champion_row = metrics_df.sort_values(
        ["F1-Score", "Accuracy", "ROC-AUC"], ascending=False
    ).iloc[0]
    champion_name = champion_row["Model Classifier"]
    logger.info(
        "Champion Selection: %s (F1=%.4f, Accuracy=%.2f%%, ROC-AUC=%.4f)",
        champion_name, champion_row["F1-Score"], champion_row["Accuracy"], champion_row["ROC-AUC"],
    )
    return champion_name, fitted_models[champion_name]


def save_model_comparison_plot(metrics_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(9, 6))
    plot_df = metrics_df.melt(
        id_vars="Model Classifier",
        value_vars=["Accuracy", "Precision", "Recall"],
        var_name="Metric", value_name="Score",
    )
    plot_df["Score"] = plot_df["Score"] / 100
    sns.barplot(data=plot_df, x="Metric", y="Score", hue="Model Classifier", ax=ax)
    ax.set_title("Performance Metric Comparison Across Models")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.0)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "07_model_comparison.png"), dpi=110)
    plt.close(fig)


def save_confusion_matrix_plot(champion_name, y_test, y_pred):
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["Approved", "Rejected"], yticklabels=["Approved", "Rejected"])
    ax.set_title(f"Confusion Matrix - {champion_name} (Champion)")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "08_best_model_confusion_matrix.png"), dpi=110)
    plt.close(fig)


def save_feature_importance_plot(champion_model, feature_names):
    if not hasattr(champion_model, "feature_importances_"):
        logger.info("Champion model has no feature_importances_ attribute; skipping plot.")
        return

    importances = pd.Series(champion_model.feature_importances_, index=feature_names)
    top_n = importances.sort_values(ascending=False).head(15)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.barplot(x=top_n.values, y=top_n.index, hue=top_n.index, palette="mako", legend=False, ax=ax)
    ax.set_title("Feature Importances (Which Demographics Impact Score Decisions)")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "09_feature_importances.png"), dpi=110)
    plt.close(fig)


def run_training_pipeline(X_train, X_test, y_train, y_test, feature_names):
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)

    fitted_models = train_and_tune_models(X_train, y_train)
    metrics_df, predictions_cache = evaluate_models(fitted_models, X_test, y_test)

    metrics_df.to_csv(os.path.join(PROCESSED_DIR, "model_comparison_metrics.csv"), index=False)
    save_model_comparison_plot(metrics_df)

    champion_name, champion_model = select_champion(metrics_df, fitted_models)
    y_pred_champion, _ = predictions_cache[champion_name]

    save_confusion_matrix_plot(champion_name, y_test, y_pred_champion)
    save_feature_importance_plot(champion_model, feature_names)

    joblib.dump(champion_model, os.path.join(MODELS_DIR, "best_model.joblib"))
    with open(os.path.join(MODELS_DIR, "champion_name.txt"), "w") as f:
        f.write(champion_name)

    logger.info("Saved champion model (%s) to models/best_model.joblib", champion_name)
    return champion_name, champion_model, metrics_df


if __name__ == "__main__":
    from data_pipeline import load_and_merge_raw
    from data_preprocessing import engineer_features, split_and_fit_preprocessor

    merged = load_and_merge_raw()
    engineered = engineer_features(merged)
    X_train, X_test, y_train, y_test, feature_names = split_and_fit_preprocessor(engineered)
    run_training_pipeline(X_train, X_test, y_train, y_test, feature_names)
