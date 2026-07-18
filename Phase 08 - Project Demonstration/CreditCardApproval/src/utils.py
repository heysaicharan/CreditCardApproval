"""
src/utils.py

Dataset acquisition utilities for the Credit Card Approval Prediction project.

The original project sources two files from the Kaggle "Credit Card Approval
Prediction" dataset (rikdifos/credit-card-approval-prediction):
    - application_record.csv  (applicant demographic / financial data)
    - credit_record.csv       (monthly repayment status history)

If those two files already exist under data/raw/, they are used as-is.
Otherwise, a realistic synthetic dataset with an identical schema is generated
so the rest of the pipeline (cleaning, feature engineering, training, the
Flask app) can run end-to-end without requiring network access or Kaggle
credentials. Drop the real CSVs into data/raw/ at any time and re-run
build_assets.py to switch from synthetic to real data automatically.
"""

import logging
import os

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
APPLICATION_PATH = os.path.join(RAW_DIR, "application_record.csv")
CREDIT_PATH = os.path.join(RAW_DIR, "credit_record.csv")


def _generate_synthetic_application_data(n_applicants: int, rng: np.random.Generator) -> pd.DataFrame:
    """Builds a synthetic version of application_record.csv with the same columns
    and value conventions as the real Kaggle dataset (negative DAYS_BIRTH /
    DAYS_EMPLOYED, categorical codes, etc.)."""

    ids = np.arange(5008804, 5008804 + n_applicants)

    gender = rng.choice(["M", "F"], size=n_applicants, p=[0.33, 0.67])
    own_car = rng.choice(["Y", "N"], size=n_applicants, p=[0.4, 0.6])
    own_realty = rng.choice(["Y", "N"], size=n_applicants, p=[0.65, 0.35])
    children = rng.choice([0, 1, 2, 3, 4], size=n_applicants, p=[0.7, 0.15, 0.1, 0.03, 0.02])

    income = np.round(rng.lognormal(mean=11.9, sigma=0.45, size=n_applicants) / 4500) * 4500
    income = np.clip(income, 27000, 1600000)

    income_type = rng.choice(
        ["Working", "Commercial associate", "Pensioner", "State servant", "Student"],
        size=n_applicants, p=[0.51, 0.23, 0.17, 0.08, 0.01],
    )
    education = rng.choice(
        ["Secondary / secondary special", "Higher education", "Incomplete higher",
         "Lower secondary", "Academic degree"],
        size=n_applicants, p=[0.66, 0.24, 0.07, 0.02, 0.01],
    )
    family_status = rng.choice(
        ["Married", "Single / not married", "Civil marriage", "Separated", "Widow"],
        size=n_applicants, p=[0.68, 0.13, 0.09, 0.06, 0.04],
    )
    housing_type = rng.choice(
        ["House / apartment", "With parents", "Municipal apartment",
         "Rented apartment", "Office apartment", "Co-op apartment"],
        size=n_applicants, p=[0.88, 0.05, 0.03, 0.02, 0.01, 0.01],
    )

    # DAYS_BIRTH: negative days from "today"; ages roughly 21-70
    age_years = rng.uniform(21, 70, size=n_applicants)
    days_birth = -(age_years * 365.25).astype(int)

    # DAYS_EMPLOYED: negative days if employed, large positive constant (365243) if a pensioner/unemployed
    is_pensioner = income_type == "Pensioner"
    years_employed = rng.uniform(0, 40, size=n_applicants)
    days_employed = -(years_employed * 365.25).astype(int)
    days_employed[is_pensioner] = 365243  # matches the real dataset's anomalous sentinel code

    mobil = np.ones(n_applicants, dtype=int)
    work_phone = rng.choice([0, 1], size=n_applicants, p=[0.77, 0.23])
    phone = rng.choice([0, 1], size=n_applicants, p=[0.72, 0.28])
    email = rng.choice([0, 1], size=n_applicants, p=[0.91, 0.09])

    occupation_choices = [
        "Laborers", "Core staff", "Sales staff", "Managers", "Drivers",
        "High skill tech staff", "Accountants", "Medicine staff",
        "Cooking staff", "Security staff", np.nan,
    ]
    occupation = rng.choice(occupation_choices, size=n_applicants,
                             p=[0.16, 0.14, 0.13, 0.11, 0.09, 0.07, 0.06, 0.05, 0.04, 0.03, 0.12])

    fam_members = np.clip(children + rng.choice([1, 2], size=n_applicants, p=[0.35, 0.65]), 1, 7)

    df = pd.DataFrame({
        "ID": ids,
        "CODE_GENDER": gender,
        "FLAG_OWN_CAR": own_car,
        "FLAG_OWN_REALTY": own_realty,
        "CNT_CHILDREN": children,
        "AMT_INCOME_TOTAL": income,
        "NAME_INCOME_TYPE": income_type,
        "NAME_EDUCATION_TYPE": education,
        "NAME_FAMILY_STATUS": family_status,
        "NAME_HOUSING_TYPE": housing_type,
        "DAYS_BIRTH": days_birth,
        "DAYS_EMPLOYED": days_employed,
        "FLAG_MOBIL": mobil,
        "FLAG_WORK_PHONE": work_phone,
        "FLAG_PHONE": phone,
        "FLAG_EMAIL": email,
        "OCCUPATION_TYPE": occupation,
        "CNT_FAM_MEMBERS": fam_members.astype(float),
    })
    return df


def _generate_synthetic_credit_records(app_df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Builds a synthetic credit_record.csv: a monthly status log per ID.

    A latent 'risk factor' derived loosely from income/education/employment
    drives the probability of ever going 30+ days overdue, so the resulting
    TARGET has realistic-ish, learnable structure (~12% high risk).
    """
    rows = []
    status_pool_good = ["C", "X", "0"]

    risk_score = (
        -0.35 * (app_df["AMT_INCOME_TOTAL"] / app_df["AMT_INCOME_TOTAL"].median())
        + 0.4 * (app_df["NAME_EDUCATION_TYPE"] == "Lower secondary").astype(float)
        + 0.25 * (app_df["NAME_INCOME_TYPE"] == "Working").astype(float)
        - 0.2 * (app_df["FLAG_OWN_REALTY"] == "Y").astype(float)
        + rng.normal(0, 0.5, size=len(app_df))
    )
    # Flag roughly the riskiest 12% of applicants as "ever went 30+ days overdue",
    # matching the ~88% approved / 12% default split described in the project docs.
    risk_threshold = np.quantile(risk_score, 0.88)
    is_bad_applicant = risk_score.values >= risk_threshold

    for idx, applicant_id in enumerate(app_df["ID"]):
        n_months = rng.integers(1, 25)
        bad_applicant = is_bad_applicant[idx]
        guaranteed_bad_month = rng.integers(0, n_months) if bad_applicant else -1
        for m in range(n_months):
            months_balance = -m
            if bad_applicant and (m == guaranteed_bad_month or rng.random() < 0.35):
                status = rng.choice(["1", "2", "3", "4", "5"], p=[0.55, 0.2, 0.12, 0.08, 0.05])
            else:
                status = rng.choice(status_pool_good, p=[0.55, 0.35, 0.10])
            rows.append((applicant_id, months_balance, status))

    return pd.DataFrame(rows, columns=["ID", "MONTHS_BALANCE", "STATUS"])


def ensure_datasets(n_applicants: int = 36000, seed: int = 42) -> tuple[str, str]:
    """Ensures application_record.csv and credit_record.csv exist under data/raw/.

    Returns the paths to both files. Uses real files if present; otherwise
    generates a synthetic dataset with the same schema/conventions.
    """
    os.makedirs(RAW_DIR, exist_ok=True)

    if os.path.exists(APPLICATION_PATH) and os.path.exists(CREDIT_PATH):
        logger.info("Found existing raw data files - using real data from data/raw/")
        return APPLICATION_PATH, CREDIT_PATH

    logger.info("Raw data not found - generating synthetic dataset (%d applicants) for pipeline demo", n_applicants)
    rng = np.random.default_rng(seed)

    app_df = _generate_synthetic_application_data(n_applicants, rng)
    credit_df = _generate_synthetic_credit_records(app_df, rng)

    app_df.to_csv(APPLICATION_PATH, index=False)
    credit_df.to_csv(CREDIT_PATH, index=False)

    logger.info("Synthetic application_record.csv (%d rows) written to %s", len(app_df), APPLICATION_PATH)
    logger.info("Synthetic credit_record.csv (%d rows) written to %s", len(credit_df), CREDIT_PATH)

    return APPLICATION_PATH, CREDIT_PATH


if __name__ == "__main__":
    ensure_datasets()
