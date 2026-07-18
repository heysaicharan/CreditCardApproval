# Credit Card Approval Prediction

A Machine Learning-based web application that automates credit card approval
decisions by predicting applicant eligibility from personal, financial, and
employment information.

## Overview

- **Presentation Layer** — responsive HTML/CSS/Flask-templates dashboard for
  applicant submissions and model monitoring.
- **Application Layer** — Flask backend that validates input, preprocesses
  data, and serves predictions.
- **Machine Learning Layer** — data cleaning, feature engineering, model
  training/tuning (Logistic Regression, Decision Tree, Random Forest,
  XGBoost), evaluation, and champion selection.

The production **champion model is a Random Forest classifier** selected for
its best F1-score / accuracy / ROC-AUC tradeoff on held-out test data.

## Project Structure

```
credit-card-approval-prediction/
├── data/
│   ├── raw/            # application_record.csv, credit_record.csv
│   └── processed/      # merged data, model_comparison_metrics.csv
├── models/              # preprocessor.joblib, best_model.joblib, feature_names.joblib
├── notebooks/           # exploratory notebooks (optional)
├── src/
│   ├── utils.py                 # dataset acquisition (real or synthetic fallback)
│   ├── data_pipeline.py         # target engineering + merge
│   ├── data_preprocessing.py    # feature engineering + ColumnTransformer
│   ├── eda.py                   # dataset insight plots
│   ├── train_models.py          # full GridSearchCV training + evaluation
│   ├── train_champion.py        # fast production retrain of the champion
│   └── inspect_data.py          # quick dataset sanity check
├── static/
│   ├── css/style.css
│   ├── js/app.js
│   └── images/plots/    # generated dashboard charts
├── templates/
│   ├── index.html       # dashboard (form / performance / insights)
│   └── result.html      # evaluation assessment page
├── app.py                # Flask application
├── build_assets.py       # full production build pipeline
├── requirements.txt
├── render.yaml           # Render deployment config
└── runtime.txt
```

## Getting Started

### 1. Create a virtual environment

```bash
python -m venv venv
```

**PowerShell**: `.\venv\Scripts\Activate.ps1`
**Command Prompt**: `venv\Scripts\activate.bat`
**macOS/Linux**: `source venv/bin/activate`

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Provide data (optional)

Drop the real Kaggle **Credit Card Approval Prediction** dataset
(`application_record.csv` and `credit_record.csv`) into `data/raw/`. If these
files are absent, `build_assets.py` automatically generates a schema-matching
synthetic dataset so you can run the full pipeline immediately.

### 4. Run the production build pipeline

```bash
python build_assets.py
```

This cleans and merges the raw data, engineers features, fits and saves the
preprocessing pipeline, generates all EDA/dashboard plots, and trains + saves
the champion Random Forest model.

### 5. Start the local server

```bash
python app.py
```

Navigate to **http://127.0.0.1:5000**.

## Deployment (Render)

`render.yaml` is configured to install dependencies, run `build_assets.py`
during the build step, and serve the app with `gunicorn`. Connect the repo to
Render and it will deploy automatically.

## Model Performance (reference run)

| Model               | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---------------------|----------|-----------|--------|----------|---------|
| Logistic Regression | 57.89%   | 13.66%    | 48.48% | 0.2132   | 0.5501  |
| Decision Tree        | 67.40%   | 21.22%    | 65.27% | 0.3203   | 0.7181  |
| XGBoost              | 78.77%   | 29.56%    | 58.16% | 0.3920   | 0.7510  |
| **Random Forest (Champion)** | **80.44%** | **30.99%** | 53.96% | **0.3937** | **0.7559** |

## Future Improvements

- Database integration (e.g., PostgreSQL) for audit logging
- Real-time applicant data ingestion via credit agency APIs
- Automated bias detection checks
- Explainable AI (SHAP) integration for individual decision breakdowns
