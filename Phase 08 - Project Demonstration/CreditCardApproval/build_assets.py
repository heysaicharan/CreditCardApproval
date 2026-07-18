"""
build_assets.py

Milestone 6, Activity 6.1: Run Production Build Pipeline

Compiles all assets end-to-end:
    Step 1/4 - Fetch & merge raw tables, engineer the repayment TARGET
    Step 2/4 - Feature engineering, fit + serialize the preprocessing pipeline
    Step 3/4 - Generate EDA / dataset-insight plots for the dashboard
    Step 4/4 - Train the production (champion) Random Forest model and save it

Run this once before starting the Flask app for the first time (and any time
you add new data to data/raw/):

    python build_assets.py
"""

import logging
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def main():
    from data_pipeline import load_and_merge_raw
    from data_preprocessing import engineer_features, split_and_fit_preprocessor
    from eda import generate_all_eda_plots
    from train_champion import fit_and_save_champion

    logger.info("=" * 50)
    logger.info("CREDIT CARD APPROVAL PREDICTION - ASSET BUILD")
    logger.info("=" * 50)

    logger.info("Step 1/4: Fetching and merging raw datasets...")
    merged_df = load_and_merge_raw()

    logger.info("Step 2/4: Engineering features and fitting preprocessing pipeline...")
    engineered_df = engineer_features(merged_df)
    X_train, X_test, y_train, y_test, feature_names = split_and_fit_preprocessor(engineered_df)

    logger.info("Step 3/4: Generating EDA and dataset-insight plots...")
    generate_all_eda_plots(merged_df, engineered_df)

    logger.info("Step 4/4: Training production model...")
    fit_and_save_champion(X_train, y_train)

    # Also produce the model-comparison table & plots the dashboard displays,
    # using the already-fitted champion plus quick baselines for context.
    logger.info("Generating model comparison metrics for the dashboard...")
    from train_models import (evaluate_models, save_confusion_matrix_plot,
                               save_feature_importance_plot, save_model_comparison_plot)
    import joblib
    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier

    champion_model = joblib.load(os.path.join("models", "best_model.joblib"))

    quick_models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42).fit(X_train, y_train),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, class_weight="balanced", random_state=42).fit(X_train, y_train),
        "Random Forest (Champion)": champion_model,
    }

    try:
        from xgboost import XGBClassifier
        quick_models["XGBoost"] = XGBClassifier(
            scale_pos_weight=7.5, eval_metric="logloss", random_state=42
        ).fit(X_train, y_train)
    except ImportError:
        logger.warning("xgboost not installed - omitting it from the model comparison table.")

    metrics_df, predictions_cache = evaluate_models(quick_models, X_test, y_test)
    metrics_df.to_csv(os.path.join("data", "processed", "model_comparison_metrics.csv"), index=False)
    save_model_comparison_plot(metrics_df)

    champ_pred, _ = predictions_cache["Random Forest (Champion)"]
    save_confusion_matrix_plot("Random Forest", y_test, champ_pred)
    save_feature_importance_plot(champion_model, feature_names)

    logger.info("-" * 50)
    logger.info("ASSETS BUILD COMPLETED SUCCESSFULLY")
    logger.info("-" * 50)


if __name__ == "__main__":
    main()
