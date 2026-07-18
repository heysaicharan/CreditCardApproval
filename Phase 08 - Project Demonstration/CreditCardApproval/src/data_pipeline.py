"""
src/data_pipeline.py

Milestone 1, Activity 1.3: Clean and Merge Data (Repayment Target Engineering)

STATUS codes in credit_record.csv:
    C : Paid off that month
    X : No loan activity that month
    0 : 1-29 days overdue
    1 : 30-59 days overdue
    2 : 60-89 days overdue
    3 : 90-119 days overdue
    4 : 120-149 days overdue
    5 : 150+ days overdue

TARGET = 1 (High Risk / Reject) if the client EVER went 30+ days overdue (1,2,3,4,5)
TARGET = 0 (Low Risk / Approve) if the client maintained standard repayment (C, X, 0)
"""

import logging

import pandas as pd

from utils import ensure_datasets

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

BAD_STATUSES = {"1", "2", "3", "4", "5"}


def engineer_target(credit_df: pd.DataFrame) -> pd.DataFrame:
    """Collapses the monthly status log into one binary TARGET per applicant ID."""
    credit_df = credit_df.copy()
    credit_df["IS_BAD"] = credit_df["STATUS"].apply(lambda x: 1 if x in BAD_STATUSES else 0)

    # Group by ID and check if they ever had a bad month
    grouped = credit_df.groupby("ID")["IS_BAD"].max().reset_index()
    grouped.rename(columns={"IS_BAD": "TARGET"}, inplace=True)
    return grouped


def clean_and_merge(application_df: pd.DataFrame, credit_df: pd.DataFrame) -> pd.DataFrame:
    """Removes duplicate applicant records and inner-joins demographics with the
    engineered TARGET so every remaining row has both features and a label."""
    app_df = application_df.drop_duplicates(subset="ID").copy()
    grouped = engineer_target(credit_df)

    merged_df = pd.merge(app_df, grouped, on="ID", how="inner")
    logger.info(
        "Merged dataset: %d applicants with credit history (dropped %d with no credit record)",
        len(merged_df), len(app_df) - len(merged_df),
    )
    logger.info("Target distribution:\n%s", merged_df["TARGET"].value_counts(normalize=True))
    return merged_df


def load_and_merge_raw() -> pd.DataFrame:
    """Convenience entry point: ensures raw data exists, loads it, and returns the
    merged applicant + target DataFrame."""
    application_path, credit_path = ensure_datasets()
    application_df = pd.read_csv(application_path)
    credit_df = pd.read_csv(credit_path, dtype={"STATUS": str})
    return clean_and_merge(application_df, credit_df)


if __name__ == "__main__":
    merged = load_and_merge_raw()
    out_path = "../data/processed/merged_applicants.csv"
    merged.to_csv(out_path, index=False)
    logger.info("Saved merged dataset to %s (%d rows)", out_path, len(merged))
