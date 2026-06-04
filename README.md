# Customer Churn Prediction with Explainable AI (SHAP)

> End-to-end ML pipeline predicting telecom customer churn with XGBoost, explained through SHAP values, served via FastAPI, and visualized in a Streamlit dashboard.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-orange)
![SHAP](https://img.shields.io/badge/SHAP-0.44%2B-red)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-green?logo=fastapi)
![Streamlit](https://img.shields.io/badge/Streamlit-1.33%2B-FF4B4B?logo=streamlit)

## Overview

This project builds a **Customer Churn Prediction** system using the Telco Customer Churn dataset (7,043 records from IBM/Kaggle). Starting from a Logistic Regression baseline (~0.85 ROC-AUC), we engineer **14 domain-specific features** that lift XGBoost F1 from 0.55 → 0.62, then apply **GridSearchCV hyperparameter tuning** with **optimal threshold calibration** to achieve **0.85 ROC-AUC** and an F1 of **0.64**. Model decisions are made interpretable using **SHAP TreeExplainer**, revealing that contract type, tenure, and monthly charges are the top-3 churn drivers. The model is deployed as a **FastAPI REST API** with `/predict` and `/explain` endpoints, and a **Streamlit dashboard** provides an interactive interface for risk scoring and global feature analysis.

## Results

| Model | Accuracy | ROC-AUC | F1 Score |
|---|---|---|---|
| Logistic Regression (baseline) | ~75% | ~0.85 | ~0.62 |
| XGBoost (raw features) | ~78% | ~0.83 | ~0.55 |
| XGBoost + Feature Engineering | ~76% | ~0.83 | ~0.62 |
| **XGBoost + GridSearchCV (final)** | **~78%** | **~0.85** | **~0.64** |

> **Note:** Metrics are produced by `src/train.py` and may vary by ±1% depending on random seed. The table above reflects typical results.

## Feature Engineering

14 engineered features that improved XGBoost F1 from 0.55 → 0.62:

| # | Feature | Description |
|---|---------|-------------|
| 1 | `tenure_quartile` | Tenure bucketed into Q1–Q4 quartiles |
| 2 | `monthly_to_total_ratio` | MonthlyCharges / (TotalCharges + ε) |
| 3 | `contract_x_internet` | Contract × InternetService interaction term |
| 4 | `has_streaming` | Has any streaming service (TV or Movies) |
| 5 | `num_addon_services` | Count of add-on services (0–6) |
| 6 | `avg_charge_per_month` | TotalCharges / (tenure + 1) |
| 7 | `high_value_flag` | MonthlyCharges > $70 |
| 8 | `tenure_x_contract` | Tenure × Contract (numeric interaction) |
| 9 | `is_new_customer` | Tenure ≤ 6 months |
| 10 | `has_phone_and_internet` | Has both phone and internet |
| 11 | `auto_payment` | Uses automatic payment method |
| 12 | `excess_charge_flag` | Monthly > 1.5× average charge per month |
| 13 | `senior_alone` | Senior citizen without partner/dependents |
| 14 | `monthly_charge_bucket` | Monthly charges in Low/Medium/High/Premium tiers |

## Architecture

```mermaid
graph LR
    A[📊 Telco Dataset<br>7,043 records] --> B[🔧 Preprocessing<br>+ 14 Features]
    B --> C[🤖 XGBoost<br>+ GridSearchCV]
    C --> D[💾 Model Artifacts<br>.pkl files]
    D --> E[⚡ FastAPI<br>/predict /explain]
    D --> F[🔍 SHAP<br>TreeExplainer]
    E --> G[🖥️ Streamlit<br>Dashboard]
    F --> G
    
    style A fill:#e3f2fd
    style B fill:#f3e5f5
    style C fill:#fff3e0
    style D fill:#e8f5e9
    style E fill:#fce4ec
    style F fill:#fff8e1
    style G fill:#e0f7fa
```

## Project Structure

```
├── README.md                       # This file
├── requirements.txt                # Python dependencies
├── .gitignore
├── data/
│   ├── download_data.py            # Dataset download script
│   └── telco_churn.csv             # Raw dataset (auto-downloaded)
├── notebooks/
│   └── 01_eda_and_modeling.ipynb   # EDA + training notebook
├── src/
│   ├── __init__.py
│   ├── preprocess.py               # Data cleaning + 14 feature engineering
│   ├── train.py                    # Full training pipeline (4 models)
│   ├── evaluate.py                 # Metrics, ROC curve, confusion matrix
│   └── explain.py                  # SHAP beeswarm + waterfall plots
├── models/
│   ├── xgb_model.pkl               # Trained XGBoost model
│   ├── preprocessor.pkl            # Fitted ColumnTransformer
│   └── feature_names.pkl           # Feature name list
├── api/
│   ├── __init__.py
│   ├── main.py                     # FastAPI app (/predict, /explain, /health)
│   ├── schemas.py                  # Pydantic I/O schemas
│   └── utils.py                    # Model loading + inference utils
├── app/
│   └── streamlit_app.py            # Interactive dashboard
├── outputs/
│   ├── shap_beeswarm.png           # SHAP feature importance
│   ├── confusion_matrix.png        # Confusion matrix
│   └── roc_curve.png               # ROC curve
└── tests/
    ├── test_preprocess.py          # Feature engineering tests
    └── test_api.py                 # API endpoint tests
```

## Quick Start

### 1. Clone and install

```bash
git clone https://github.com/yourusername/customer-churn-prediction-xai.git
cd customer-churn-prediction-xai
pip install -r requirements.txt
```

### 2. Download data

```bash
python data/download_data.py
```

### 3. Train the model

```bash
# Full training with GridSearchCV (~10-30 min)
python src/train.py

# Quick training with reduced grid (~2-5 min)
python src/train.py --quick
```

This will:
- Download the dataset (if not present)
- Train 4 models (LR baseline → XGBoost → XGBoost + features → XGBoost + GridSearchCV)
- Save the best model to `models/xgb_model.pkl`
- Generate evaluation plots in `outputs/`
- Generate SHAP beeswarm plot in `outputs/`

### 4. Start the API

```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

Visit http://localhost:8000/docs for interactive Swagger UI.

### 5. Launch the dashboard

```bash
streamlit run app/streamlit_app.py
```

### 6. Run tests

```bash
pytest tests/ -v
```

## API Usage

### Health Check

```bash
curl http://localhost:8000/health
```

```json
{"status": "ok", "model": "xgboost", "version": "1.0"}
```

### Predict Churn

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 1,
    "PhoneService": "No",
    "MultipleLines": "No phone service",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 29.85,
    "TotalCharges": 29.85
  }'
```

```json
{
  "customer_id": null,
  "churn_probability": 0.6523,
  "churn_label": "Churn",
  "risk_level": "High"
}
```

### Explain Prediction

```bash
curl -X POST http://localhost:8000/explain \
  -H "Content-Type: application/json" \
  -d '{
    "tenure": 1,
    "Contract": "Month-to-month",
    "InternetService": "Fiber optic",
    "MonthlyCharges": 95.00,
    "TotalCharges": 95.00
  }'
```

```json
{
  "shap_values": {"Contract": 0.823, "tenure": 0.654, "MonthlyCharges": 0.412, "...": "..."},
  "waterfall_plot_b64": "iVBORw0KGgo...",
  "top_features": [
    {"feature": "Contract", "shap_value": 0.823, "direction": "increases"},
    {"feature": "tenure", "shap_value": 0.654, "direction": "increases"},
    {"feature": "MonthlyCharges", "shap_value": 0.412, "direction": "increases"}
  ],
  "base_value": -0.312,
  "prediction": 0.8721
}
```

## SHAP Explanations

### Global Feature Importance (Beeswarm)

The SHAP beeswarm plot reveals the **top drivers of churn** across all customers:

1. **Contract type** — Month-to-month contracts strongly increase churn risk
2. **Tenure** — New customers (low tenure) are much more likely to churn
3. **Monthly charges** — Higher monthly charges correlate with increased churn

> After training, the beeswarm plot is saved to `outputs/shap_beeswarm.png`

### Local Explanations (Waterfall)

For any individual customer, the SHAP waterfall plot shows exactly **which features pushed the prediction toward or away from churn**, enabling actionable retention strategies.

## Tech Stack

| Component | Technology |
|-----------|-----------|
| ML Model | XGBoost with GridSearchCV |
| Explainability | SHAP TreeExplainer |
| API | FastAPI + Uvicorn |
| Dashboard | Streamlit |
| Preprocessing | Scikit-Learn, Pandas |
| Visualization | Matplotlib, Seaborn |
| Testing | Pytest, HTTPX |

## License

MIT License — see [LICENSE](LICENSE) for details.
