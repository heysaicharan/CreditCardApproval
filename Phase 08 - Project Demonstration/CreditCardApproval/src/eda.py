"""
src/eda.py

Activity 3.3 (part): EDA plot generation used by the "Dataset Insights" dashboard panel.

Generates:
    01_target_distribution.png      - Class balance percentages
    02_income_distribution.png      - Income density split by credit risk
    05_rejection_by_education.png   - Default rates across degrees
    06_correlation_heatmap.png      - Linear associations
"""

import logging
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

PLOTS_DIR = os.path.join(os.path.dirname(__file__), "..", "static", "images", "plots")

sns.set_theme(style="whitegrid")


def plot_target_distribution(df: pd.DataFrame):
    counts = df["TARGET"].value_counts().sort_index()
    pcts = counts / counts.sum() * 100

    fig, ax = plt.subplots(figsize=(6, 5))
    bars = ax.bar(counts.index.astype(str), counts.values,
                   color=["#5ab4a1", "#e2795a"])
    for bar, pct in zip(bars, pcts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + counts.max() * 0.01,
                f"{pct:.1f}%", ha="center", fontweight="bold")
    ax.set_title("Distribution of Credit Approval Target\n(0 = Approved/Good, 1 = Rejected/Bad)")
    ax.set_xlabel("Target Status")
    ax.set_ylabel("Number of Applicants")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "01_target_distribution.png"), dpi=110)
    plt.close(fig)


def plot_income_distribution(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7, 5))
    for target_val, color, label in [(0, "#5ab4a1", "Approved (0)"), (1, "#e2795a", "Rejected (1)")]:
        subset = df.loc[df["TARGET"] == target_val, "AMT_INCOME_TOTAL"]
        subset = subset[subset < subset.quantile(0.99)]
        sns.kdeplot(subset, ax=ax, fill=True, alpha=0.4, color=color, label=label)
    ax.set_title("Income Distribution by Credit Risk")
    ax.set_xlabel("Annual Income ($)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "02_income_distribution.png"), dpi=110)
    plt.close(fig)


def plot_rejection_by_education(df: pd.DataFrame):
    rates = df.groupby("NAME_EDUCATION_TYPE")["TARGET"].mean().sort_values()
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.barplot(x=rates.values, y=rates.index, hue=rates.index, palette="viridis", legend=False, ax=ax)
    ax.set_title("Rejection (High-Risk) Rate by Education Level")
    ax.set_xlabel("Rejection Rate (Proportion of Target = 1)")
    ax.set_ylabel("Education Level")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "05_rejection_by_education.png"), dpi=110)
    plt.close(fig)


def plot_correlation_heatmap(engineered_df: pd.DataFrame):
    numeric_cols = engineered_df.select_dtypes(include="number")
    corr = numeric_cols.corr()
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr, cmap="coolwarm", center=0, annot=False, ax=ax)
    ax.set_title("Correlation Heatmap - Numeric Features")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "06_correlation_heatmap.png"), dpi=110)
    plt.close(fig)


def generate_all_eda_plots(merged_df: pd.DataFrame, engineered_df: pd.DataFrame):
    os.makedirs(PLOTS_DIR, exist_ok=True)
    plot_target_distribution(merged_df)
    plot_income_distribution(merged_df)
    plot_rejection_by_education(merged_df)
    plot_correlation_heatmap(engineered_df)
    logger.info("EDA plots saved to %s", PLOTS_DIR)


if __name__ == "__main__":
    from data_pipeline import load_and_merge_raw
    from data_preprocessing import engineer_features

    merged = load_and_merge_raw()
    engineered = engineer_features(merged)
    generate_all_eda_plots(merged, engineered)
