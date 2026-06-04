"""
SHAP Explainability Module for Telco Customer Churn Prediction.

Uses SHAP TreeExplainer to generate:
    - Global explanations: Beeswarm plot showing feature importance across all customers
    - Local explanations: Waterfall plot for individual customer predictions

Top-3 drivers typically emerge as: Contract type, Tenure, Monthly charges.
"""

import base64
import io
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from xgboost import XGBClassifier


# ──────────────────────────────────────────────
# Global Explanations
# ──────────────────────────────────────────────

def generate_global_explanations(
    model: XGBClassifier,
    X: pd.DataFrame,
    feature_names: list[str],
    output_path: Optional[Path] = None,
) -> shap.Explanation:
    """Generate and save the SHAP beeswarm plot for global feature importance.

    Args:
        model: Trained XGBoost model.
        X: Feature DataFrame (test set or sample).
        feature_names: List of feature column names.
        output_path: Directory to save the beeswarm plot.

    Returns:
        SHAP Explanation object.
    """
    if output_path is None:
        output_path = Path(__file__).resolve().parent.parent / "outputs"
    output_path.mkdir(parents=True, exist_ok=True)

    print("  ⏳ Computing SHAP values (TreeExplainer)...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X)

    # Ensure feature names are set
    shap_values.feature_names = feature_names

    # Generate beeswarm plot
    print("  📊 Generating beeswarm plot...")
    fig, ax = plt.subplots(figsize=(12, 8))
    shap.plots.beeswarm(shap_values, show=False, max_display=20)

    plt.title("SHAP Feature Importance — Global Beeswarm Plot", fontsize=14, fontweight="bold")
    plt.tight_layout()

    save_path = output_path / "shap_beeswarm.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close("all")

    print(f"  ✓ Beeswarm plot saved: {save_path}")

    # Print top features
    mean_abs_shap = np.abs(shap_values.values).mean(axis=0)
    feature_importance = sorted(
        zip(feature_names, mean_abs_shap),
        key=lambda x: x[1],
        reverse=True,
    )
    print("\n  Top 10 features by mean |SHAP value|:")
    for i, (name, val) in enumerate(feature_importance[:10], 1):
        print(f"    {i:2d}. {name:<30s} {val:.4f}")

    return shap_values


# ──────────────────────────────────────────────
# Local Explanations
# ──────────────────────────────────────────────

def explain_customer(
    model: XGBClassifier,
    customer_df: pd.DataFrame,
    feature_names: list[str],
    idx: int = 0,
) -> dict:
    """Generate a SHAP waterfall explanation for a single customer.

    Args:
        model: Trained XGBoost model.
        customer_df: DataFrame with customer features (can be single or multi-row).
        feature_names: List of feature column names.
        idx: Row index in customer_df to explain.

    Returns:
        Dictionary containing:
            - shap_values: dict of {feature_name: shap_value}
            - waterfall_plot_b64: Base64-encoded PNG of the waterfall plot
            - top_features: List of top-3 contributing features
            - base_value: Expected value (base prediction)
            - prediction: Model's predicted probability
    """
    explainer = shap.TreeExplainer(model)

    # Get SHAP values for the customer
    if len(customer_df) > 1:
        single_row = customer_df.iloc[[idx]]
    else:
        single_row = customer_df
        idx = 0

    shap_explanation = explainer(single_row)
    shap_vals = shap_explanation[0]
    shap_vals.feature_names = feature_names

    # Build SHAP values dictionary
    shap_dict: dict[str, float] = {}
    for fname, sval in zip(feature_names, shap_vals.values):
        shap_dict[fname] = float(sval)

    # Get top features by absolute SHAP value
    sorted_features = sorted(
        shap_dict.items(),
        key=lambda x: abs(x[1]),
        reverse=True,
    )
    top_features = [
        {"feature": name, "shap_value": val, "direction": "increases" if val > 0 else "decreases"}
        for name, val in sorted_features[:3]
    ]

    # Generate waterfall plot as base64
    waterfall_b64 = _generate_waterfall_b64(shap_vals)

    # Get prediction probability
    pred_prob = float(model.predict_proba(single_row)[:, 1][0])

    return {
        "shap_values": shap_dict,
        "waterfall_plot_b64": waterfall_b64,
        "top_features": top_features,
        "base_value": float(shap_vals.base_values),
        "prediction": pred_prob,
    }


def _generate_waterfall_b64(shap_explanation: shap.Explanation) -> str:
    """Generate a SHAP waterfall plot and return as base64-encoded PNG.

    Args:
        shap_explanation: SHAP Explanation object for a single prediction.

    Returns:
        Base64-encoded PNG string.
    """
    fig, ax = plt.subplots(figsize=(10, 7))
    shap.plots.waterfall(shap_explanation, show=False, max_display=15)

    plt.title("SHAP Waterfall — Individual Prediction Explanation", fontsize=12, fontweight="bold")
    plt.tight_layout()

    # Save to bytes buffer
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close("all")

    buf.seek(0)
    b64_str = base64.b64encode(buf.read()).decode("utf-8")
    buf.close()

    return b64_str
