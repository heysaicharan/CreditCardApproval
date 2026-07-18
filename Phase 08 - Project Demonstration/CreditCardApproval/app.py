"""
app.py

Milestone 4: Flask Backend & API Development

Activity 4.1: Load Assets and Define Portals
Activity 4.2: Define Route Handlers
"""

import logging
import os
import sys

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from data_preprocessing import CATEGORICAL_FEATURES, NUMERICAL_FEATURES, PASSTHROUGH_FEATURES  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

app = Flask(__name__)

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "data", "processed")

# --- Activity 4.1: Load Assets and Define Portals ---
preprocessor = joblib.load(os.path.join(MODELS_DIR, "preprocessor.joblib"))
model = joblib.load(os.path.join(MODELS_DIR, "best_model.joblib"))

try:
    with open(os.path.join(MODELS_DIR, "champion_name.txt")) as f:
        CHAMPION_NAME = f.read().strip()
except FileNotFoundError:
    CHAMPION_NAME = "Random Forest"

FEATURE_COLUMNS = NUMERICAL_FEATURES + CATEGORICAL_FEATURES + PASSTHROUGH_FEATURES


def build_metrics_table():
    """Loads the model comparison CSV built by build_assets.py / train_models.py."""
    csv_path = os.path.join(PROCESSED_DIR, "model_comparison_metrics.csv")
    if not os.path.exists(csv_path):
        return []
    df = pd.read_csv(csv_path)
    return df.to_dict(orient="records")


def risk_category(prob_default: float) -> str:
    """Low Risk <=25%, Medium Risk 25-60%, High Risk >60%."""
    if prob_default <= 0.25:
        return "Low Risk"
    if prob_default <= 0.60:
        return "Medium Risk"
    return "High Risk"


def build_decision_rationale(input_row: dict, prediction: int, prob_default: float) -> str:
    if prediction == 0:
        return (
            "The applicant profile exhibits positive repayment markers. The debt-to-income "
            "ratio and tenure stability are within acceptable thresholds, predicting a low "
            "likelihood of repayment default. Credit card issuance is recommended."
        )
    return (
        "The applicant profile exhibits elevated risk markers relative to the historical "
        "repayment population. Income stability, employment tenure, or family/financial "
        "obligations suggest a higher likelihood of repayment default. Manual underwriting "
        "review is recommended before issuance."
    )


# --- Activity 4.2: Define Route Handlers ---

@app.route("/")
def home():
    """Home Endpoint: renders the portal, parses the metrics comparison CSV,
    and builds the performance table."""
    metrics_records = build_metrics_table()
    return render_template(
        "index.html",
        metrics_records=metrics_records,
        champion_name=CHAMPION_NAME,
    )


@app.route("/predict", methods=["POST"])
def predict():
    """Prediction Endpoint: receives the applicant form details, formats them
    into a DataFrame matching training features, applies the pre-fitted
    preprocessing transformations, runs the Random Forest classifier, and
    calculates risk scores."""
    form = request.form

    is_unemployed = 1 if form.get("employment_status") == "unemployed" else 0
    years_employed = 0.0 if is_unemployed else float(form.get("years_employed", 0) or 0)

    input_row = {
        "AMT_INCOME_TOTAL": float(form.get("amt_income_total", 0) or 0),
        "AGE": float(form.get("age", 0) or 0),
        "YEARS_EMPLOYED": years_employed,
        "CNT_CHILDREN": int(form.get("cnt_children", 0) or 0),
        "CNT_FAM_MEMBERS": float(form.get("cnt_fam_members", 1) or 1),
        "CODE_GENDER": form.get("code_gender", "F"),
        "FLAG_OWN_CAR": form.get("flag_own_car", "N"),
        "FLAG_OWN_REALTY": form.get("flag_own_realty", "N"),
        "NAME_INCOME_TYPE": form.get("name_income_type", "Working"),
        "NAME_EDUCATION_TYPE": form.get("name_education_type", "Secondary / secondary special"),
        "NAME_FAMILY_STATUS": form.get("name_family_status", "Single / not married"),
        "NAME_HOUSING_TYPE": form.get("name_housing_type", "House / apartment"),
        "OCCUPATION_TYPE": form.get("occupation_type") or "Unknown",
        "FLAG_WORK_PHONE": 1 if form.get("flag_work_phone") == "on" else 0,
        "FLAG_PHONE": 1 if form.get("flag_phone") == "on" else 0,
        "FLAG_EMAIL": 1 if form.get("flag_email") == "on" else 0,
        "IS_UNEMPLOYED": is_unemployed,
    }

    # 1. Format into a DataFrame matching training feature order
    input_df = pd.DataFrame([input_row])[FEATURE_COLUMNS]

    # 2. Transform the raw input data using our saved preprocessor pipeline
    processed_input = preprocessor.transform(input_df)

    # 3. Predict class (0 = Approved, 1 = Rejected)
    prediction = int(model.predict(processed_input)[0])

    # 4. Extract probability of default risk
    prob_default = model.predict_proba(processed_input)[0][1]
    approval_score = round((1 - prob_default) * 100, 1)

    result = {
        "prediction": prediction,
        "status_label": "APPLICATION APPROVED" if prediction == 0 else "APPLICATION REJECTED",
        "approval_score": approval_score,
        "risk_category": risk_category(prob_default),
        "rationale": build_decision_rationale(input_row, prediction, prob_default),
        "profile": {
            "annual_income": f"Rs. {input_row['AMT_INCOME_TOTAL']:,.0f}",
            "applicant_age": f"{input_row['AGE']:.0f} years",
            "employment_duration": f"{input_row['YEARS_EMPLOYED']:.1f} years",
            "education_level": input_row["NAME_EDUCATION_TYPE"],
        },
    }

    wants_json = (
        request.headers.get("X-Requested-With") == "XMLHttpRequest"
        or request.args.get("format") == "json"
        or request.is_json
    )
    if wants_json:
        return jsonify(result)

    return render_template("result.html", result=result)


@app.route("/health")
def health():
    return jsonify({"status": "ok", "model": CHAMPION_NAME})


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
