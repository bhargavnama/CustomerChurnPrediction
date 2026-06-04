"""
API Utility Functions for Customer Churn Prediction.

Handles model loading, inference, and SHAP explanation generation
for the FastAPI endpoints.
"""

import sys
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.explain import explain_customer
from src.preprocess import preprocess_single_customer


# ──────────────────────────────────────────────
# Global state (loaded on startup)
# ──────────────────────────────────────────────

_model: Optional[XGBClassifier] = None
_feature_names: Optional[list[str]] = None
_threshold: float = 0.5

MODELS_DIR: Path = PROJECT_ROOT / "models"


def load_model() -> XGBClassifier:
    """Load the trained XGBoost model from disk.

    Returns:
        Trained XGBClassifier instance.

    Raises:
        FileNotFoundError: If the model file doesn't exist.
    """
    global _model

    model_path = MODELS_DIR / "xgb_model.pkl"
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. "
            "Run 'python src/train.py' first to train the model."
        )

    _model = joblib.load(model_path)
    print(f"✓ Model loaded from {model_path}")
    return _model


def load_feature_names() -> list[str]:
    """Load the saved feature names from disk.

    Returns:
        List of feature column names.

    Raises:
        FileNotFoundError: If the feature names file doesn't exist.
    """
    global _feature_names

    path = MODELS_DIR / "feature_names.pkl"
    if not path.exists():
        raise FileNotFoundError(
            f"Feature names not found at {path}. "
            "Run 'python src/train.py' first."
        )

    _feature_names = joblib.load(path)
    print(f"✓ Feature names loaded: {len(_feature_names)} features")
    return _feature_names


def load_threshold() -> float:
    """Load the saved optimal prediction threshold from disk.

    Returns:
        Optimal threshold value.
    """
    global _threshold

    path = MODELS_DIR / "threshold.pkl"
    if path.exists():
        _threshold = joblib.load(path)
        print(f"✓ Threshold loaded: {_threshold:.2f}")
    else:
        _threshold = 0.5
        print(f"⚠ Threshold file not found, using default: {_threshold}")
    return _threshold


def get_model() -> XGBClassifier:
    """Get the loaded model, loading it if necessary.

    Returns:
        Trained XGBClassifier instance.
    """
    global _model
    if _model is None:
        _model = load_model()
    return _model


def get_feature_names() -> list[str]:
    """Get the loaded feature names, loading if necessary.

    Returns:
        List of feature column names.
    """
    global _feature_names
    if _feature_names is None:
        _feature_names = load_feature_names()
    return _feature_names


# ──────────────────────────────────────────────
# Inference
# ──────────────────────────────────────────────

def run_inference(features_dict: dict) -> dict:
    """Run churn prediction on a single customer.

    Args:
        features_dict: Dictionary of customer features (raw, pre-encoding).

    Returns:
        Dictionary with:
            - churn_probability: float (0.0 to 1.0)
            - churn_label: str ("Churn" or "No Churn")
            - risk_level: str ("Low", "Medium", or "High")
    """
    model = get_model()
    feature_names = get_feature_names()

    # Preprocess the customer data
    customer_df = preprocess_single_customer(features_dict)

    # Ensure columns match training features (in order)
    for col in feature_names:
        if col not in customer_df.columns:
            customer_df[col] = 0
    customer_df = customer_df[feature_names]

    # Predict
    prob = float(model.predict_proba(customer_df)[:, 1][0])
    label = "Churn" if prob >= _threshold else "No Churn"

    # Risk level
    if prob < 0.3:
        risk = "Low"
    elif prob < 0.6:
        risk = "Medium"
    else:
        risk = "High"

    return {
        "churn_probability": round(prob, 4),
        "churn_label": label,
        "risk_level": risk,
    }


# ──────────────────────────────────────────────
# SHAP Explanation
# ──────────────────────────────────────────────

def generate_shap_explanation(features_dict: dict) -> dict:
    """Generate SHAP explanation for a single customer.

    Args:
        features_dict: Dictionary of customer features (raw, pre-encoding).

    Returns:
        Dictionary with:
            - shap_values: dict of {feature: shap_value}
            - waterfall_plot_b64: base64 encoded PNG
            - top_features: list of top-3 feature dicts
            - base_value: float
            - prediction: float
    """
    model = get_model()
    feature_names = get_feature_names()

    # Preprocess the customer data
    customer_df = preprocess_single_customer(features_dict)

    # Ensure columns match training features (in order)
    for col in feature_names:
        if col not in customer_df.columns:
            customer_df[col] = 0
    customer_df = customer_df[feature_names]

    # Generate SHAP explanation
    result = explain_customer(model, customer_df, feature_names, idx=0)

    return result
