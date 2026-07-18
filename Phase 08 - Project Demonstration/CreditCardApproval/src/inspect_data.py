"""
src/inspect_data.py

Quick, human-readable inspection of the merged applicant dataset - shape,
dtypes, missing values, and target balance. Handy sanity check to run right
after Milestone 1 (Activity 1.2 / 1.3), before moving on to preprocessing.

Usage:
    python src/inspect_data.py
"""

import logging

from data_pipeline import load_and_merge_raw

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def inspect(df):
    print("\n=== Shape ===")
    print(df.shape)

    print("\n=== Dtypes ===")
    print(df.dtypes)

    print("\n=== Missing Values ===")
    missing = df.isna().sum()
    print(missing[missing > 0].sort_values(ascending=False))

    print("\n=== Target Balance ===")
    print(df["TARGET"].value_counts(normalize=True).mul(100).round(2).astype(str) + "%")

    print("\n=== Numeric Summary ===")
    print(df.describe().T)


if __name__ == "__main__":
    merged_df = load_and_merge_raw()
    inspect(merged_df)
