"""
Streamlit Dashboard for Customer Churn Prediction with Explainable AI.

Features:
    Tab 1 — Risk Scoring:
        - Input form for all customer features
        - Live churn probability display with color-coded risk gauge
        - SHAP waterfall plot rendered inline
        - Top 3 contributing features as a bar chart

    Tab 2 — Global Insights:
        - SHAP beeswarm plot
        - ROC curve and confusion matrix side by side
        - Model metrics summary table

Usage:
    streamlit run app/streamlit_app.py

Environment Variables:
    FASTAPI_URL: FastAPI backend URL (default: http://localhost:8000)
"""

import base64
import io
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import streamlit as st

# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────

FASTAPI_URL: str = os.getenv("FASTAPI_URL", "http://localhost:8000")
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"

# ──────────────────────────────────────────────
# Page Config
# ──────────────────────────────────────────────

st.set_page_config(
    page_title="Customer Churn Prediction — XAI Dashboard",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────
# Custom CSS
# ──────────────────────────────────────────────

st.markdown("""
<style>
    /* Main styling */
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #6c757d;
        margin-bottom: 2rem;
    }

    /* Risk gauge */
    .risk-card {
        padding: 1.5rem;
        border-radius: 12px;
        text-align: center;
        margin: 1rem 0;
    }
    .risk-low { background: linear-gradient(135deg, #d4edda, #c3e6cb); border: 2px solid #28a745; }
    .risk-medium { background: linear-gradient(135deg, #fff3cd, #ffeaa7); border: 2px solid #ffc107; }
    .risk-high { background: linear-gradient(135deg, #f8d7da, #f5c6cb); border: 2px solid #dc3545; }

    .risk-prob {
        font-size: 3rem;
        font-weight: 800;
        margin: 0.5rem 0;
    }
    .risk-label {
        font-size: 1.3rem;
        font-weight: 600;
    }

    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, #f8f9fa, #e9ecef);
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
        border: 1px solid #dee2e6;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #495057;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #6c757d;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    /* Sidebar */
    .sidebar .sidebar-content {
        background: #f8f9fa;
    }

    /* Feature importance bar */
    .feature-bar {
        display: flex;
        align-items: center;
        margin: 0.3rem 0;
    }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────
# Helper functions
# ──────────────────────────────────────────────

def call_api(endpoint: str, payload: dict) -> dict | None:
    """Call the FastAPI backend.

    Args:
        endpoint: API endpoint path (e.g., '/predict').
        payload: JSON payload to send.

    Returns:
        Response JSON dictionary, or None if the call fails.
    """
    try:
        url = f"{FASTAPI_URL}{endpoint}"
        response = requests.post(url, json=payload, timeout=30)
        response.raise_for_status()
        return response.json()
    except requests.ConnectionError:
        st.error(
            f"❌ Cannot connect to API at {FASTAPI_URL}. "
            "Make sure the FastAPI server is running:\n\n"
            "```bash\nuvicorn api.main:app --reload\n```"
        )
        return None
    except requests.RequestException as e:
        st.error(f"❌ API error: {e}")
        return None


def render_risk_gauge(probability: float, risk_level: str, label: str) -> None:
    """Render a color-coded risk gauge card.

    Args:
        probability: Churn probability (0.0 to 1.0).
        risk_level: Risk classification (Low/Medium/High).
        label: Prediction label (Churn/No Churn).
    """
    risk_class = f"risk-{risk_level.lower()}"
    color_map = {"Low": "#28a745", "Medium": "#ffc107", "High": "#dc3545"}
    color = color_map.get(risk_level, "#6c757d")

    st.markdown(f"""
    <div class="risk-card {risk_class}">
        <div class="risk-label">Churn Risk: {risk_level}</div>
        <div class="risk-prob" style="color: {color};">{probability:.1%}</div>
        <div class="risk-label">Prediction: {label}</div>
    </div>
    """, unsafe_allow_html=True)


def render_top_features_chart(top_features: list[dict]) -> None:
    """Render a horizontal bar chart of top contributing features.

    Args:
        top_features: List of dicts with 'feature', 'shap_value', 'direction'.
    """
    features = [f["feature"] for f in top_features]
    values = [f["shap_value"] for f in top_features]
    colors = ["#dc3545" if v > 0 else "#28a745" for v in values]

    fig, ax = plt.subplots(figsize=(8, 3))
    bars = ax.barh(features[::-1], values[::-1], color=colors[::-1], height=0.5)
    ax.set_xlabel("SHAP Value (impact on churn prediction)", fontsize=10)
    ax.set_title("Top Contributing Features", fontsize=12, fontweight="bold")
    ax.axvline(x=0, color="gray", linestyle="-", linewidth=0.5)
    ax.grid(axis="x", alpha=0.3)

    for bar, val in zip(bars, values[::-1]):
        ax.text(
            bar.get_width() + (0.01 if val > 0 else -0.01),
            bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}",
            va="center",
            ha="left" if val > 0 else "right",
            fontsize=9,
            fontweight="bold",
        )

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


# ──────────────────────────────────────────────
# Sidebar — Customer Feature Input
# ──────────────────────────────────────────────

def render_sidebar_inputs() -> dict:
    """Render the sidebar input form for customer features.

    Returns:
        Dictionary of customer feature values.
    """
    st.sidebar.markdown("### 👤 Customer Profile")
    st.sidebar.markdown("---")

    # Demographics
    st.sidebar.markdown("**Demographics**")
    gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
    senior = st.sidebar.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x else "No")
    partner = st.sidebar.selectbox("Partner", ["Yes", "No"])
    dependents = st.sidebar.selectbox("Dependents", ["Yes", "No"])

    st.sidebar.markdown("---")
    st.sidebar.markdown("**Account Info**")
    tenure = st.sidebar.slider("Tenure (months)", 0, 72, 12)
    contract = st.sidebar.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    paperless = st.sidebar.selectbox("Paperless Billing", ["Yes", "No"])
    payment = st.sidebar.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("**Services**")
    phone = st.sidebar.selectbox("Phone Service", ["Yes", "No"])
    multiple_lines = st.sidebar.selectbox(
        "Multiple Lines",
        ["No", "Yes", "No phone service"],
    )
    internet = st.sidebar.selectbox(
        "Internet Service",
        ["Fiber optic", "DSL", "No"],
    )
    security = st.sidebar.selectbox("Online Security", ["No", "Yes", "No internet service"])
    backup = st.sidebar.selectbox("Online Backup", ["No", "Yes", "No internet service"])
    protection = st.sidebar.selectbox("Device Protection", ["No", "Yes", "No internet service"])
    support = st.sidebar.selectbox("Tech Support", ["No", "Yes", "No internet service"])
    tv = st.sidebar.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
    movies = st.sidebar.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])

    st.sidebar.markdown("---")
    st.sidebar.markdown("**Charges**")
    monthly = st.sidebar.slider("Monthly Charges ($)", 18.0, 120.0, 70.35, step=0.05)
    total = st.sidebar.slider("Total Charges ($)", 0.0, 9000.0, 844.2, step=0.1)

    return {
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiple_lines,
        "InternetService": internet,
        "OnlineSecurity": security,
        "OnlineBackup": backup,
        "DeviceProtection": protection,
        "TechSupport": support,
        "StreamingTV": tv,
        "StreamingMovies": movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": total,
    }


# ──────────────────────────────────────────────
# Tab 1: Risk Scoring
# ──────────────────────────────────────────────

def render_risk_scoring_tab(customer_data: dict) -> None:
    """Render the Risk Scoring tab.

    Args:
        customer_data: Dictionary of customer features from sidebar.
    """
    st.markdown('<p class="main-header">🎯 Customer Churn Risk Scoring</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Enter customer details in the sidebar and click Predict to assess churn risk.</p>',
        unsafe_allow_html=True,
    )

    # Predict button
    col_btn, col_spacer = st.columns([1, 3])
    with col_btn:
        predict_clicked = st.button("🔮 Predict Churn Risk", type="primary", use_container_width=True)

    if predict_clicked:
        with st.spinner("Analyzing customer profile..."):
            # Call /predict
            pred_result = call_api("/predict", customer_data)
            if pred_result is None:
                return

            # Call /explain
            explain_result = call_api("/explain", customer_data)

        # Display results
        st.markdown("---")

        # Risk gauge + top features side by side
        col1, col2 = st.columns([1, 2])

        with col1:
            render_risk_gauge(
                pred_result["churn_probability"],
                pred_result["risk_level"],
                pred_result["churn_label"],
            )

            # Quick metrics
            st.markdown("#### 📊 Prediction Details")
            m1, m2 = st.columns(2)
            m1.metric("Probability", f"{pred_result['churn_probability']:.2%}")
            m2.metric("Risk Level", pred_result["risk_level"])

        with col2:
            if explain_result:
                st.markdown("#### 🏆 Top Contributing Factors")
                render_top_features_chart(explain_result["top_features"])

        # SHAP Waterfall Plot
        if explain_result and explain_result.get("waterfall_plot_b64"):
            st.markdown("---")
            st.markdown("#### 🔍 SHAP Waterfall — Prediction Explanation")
            st.markdown(
                "This plot shows how each feature pushes the prediction "
                "toward or away from churn."
            )

            # Decode and display the base64 waterfall plot
            img_bytes = base64.b64decode(explain_result["waterfall_plot_b64"])
            st.image(img_bytes, use_container_width=True)

            # Feature details expander
            with st.expander("📋 Full SHAP Values"):
                shap_df = pd.DataFrame(
                    list(explain_result["shap_values"].items()),
                    columns=["Feature", "SHAP Value"],
                )
                shap_df = shap_df.sort_values("SHAP Value", key=abs, ascending=False)
                shap_df = shap_df.reset_index(drop=True)
                st.dataframe(shap_df, use_container_width=True)


# ──────────────────────────────────────────────
# Tab 2: Global Insights
# ──────────────────────────────────────────────

def render_global_insights_tab() -> None:
    """Render the Global Insights tab with model performance and SHAP analysis."""
    st.markdown('<p class="main-header">📊 Global Model Insights</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Overview of model performance, feature importance, and evaluation metrics.</p>',
        unsafe_allow_html=True,
    )

    # Model metrics summary
    st.markdown("### 🏅 Model Performance Summary")
    metrics_data = {
        "Model": [
            "Logistic Regression (baseline)",
            "XGBoost (raw features)",
            "XGBoost + Feature Engineering",
            "XGBoost + GridSearchCV (final)",
        ],
        "Accuracy": ["~75%", "~78%", "~76%", "~78%"],
        "ROC-AUC": ["~0.85", "~0.83", "~0.83", "~0.85"],
        "F1 Score": ["~0.62", "~0.55", "~0.62", "~0.64"],
    }
    st.table(pd.DataFrame(metrics_data).set_index("Model"))

    st.markdown("---")

    # SHAP Beeswarm Plot
    st.markdown("### 🐝 SHAP Feature Importance (Beeswarm)")
    beeswarm_path = OUTPUTS_DIR / "shap_beeswarm.png"
    if beeswarm_path.exists():
        st.image(str(beeswarm_path), use_container_width=True)
        st.caption(
            "Each dot represents a customer. Horizontal position = SHAP value "
            "(impact on prediction). Color = feature value (red = high, blue = low)."
        )
    else:
        st.warning(
            "⚠ Beeswarm plot not found. Run `python src/train.py` to generate."
        )

    st.markdown("---")

    # ROC Curve + Confusion Matrix side by side
    st.markdown("### 📈 Evaluation Plots")
    col1, col2 = st.columns(2)

    with col1:
        roc_path = OUTPUTS_DIR / "roc_curve.png"
        if roc_path.exists():
            st.image(str(roc_path), caption="ROC Curve", use_container_width=True)
        else:
            st.warning("⚠ ROC curve not found.")

    with col2:
        cm_path = OUTPUTS_DIR / "confusion_matrix.png"
        if cm_path.exists():
            st.image(str(cm_path), caption="Confusion Matrix", use_container_width=True)
        else:
            st.warning("⚠ Confusion matrix not found.")

    st.markdown("---")

    # Feature Engineering Table
    st.markdown("### 🔧 Engineered Features")
    features_info = pd.DataFrame({
        "Feature": [
            "tenure_quartile", "monthly_to_total_ratio", "contract_x_internet",
            "has_streaming", "num_addon_services", "avg_charge_per_month",
            "high_value_flag", "tenure_x_contract", "is_new_customer",
            "has_phone_and_internet", "auto_payment", "excess_charge_flag",
            "senior_alone", "monthly_charge_bucket",
        ],
        "Description": [
            "Tenure bucketed into Q1–Q4 quartiles",
            "Ratio of monthly charges to total charges",
            "Contract × InternetService interaction term",
            "Has any streaming service (TV or Movies)",
            "Count of add-on services (0–6)",
            "Average charge per month of tenure",
            "Monthly charges > $70 flag",
            "Tenure × Contract (numeric interaction)",
            "New customer flag (tenure ≤ 6 months)",
            "Has both phone and internet service",
            "Uses automatic payment method",
            "Monthly charge > 1.5× average flag",
            "Senior citizen without partner/dependents",
            "Monthly charges bucketed into 4 tiers",
        ],
    })
    st.dataframe(features_info, use_container_width=True, hide_index=True)


# ──────────────────────────────────────────────
# Main App
# ──────────────────────────────────────────────

def main() -> None:
    """Main Streamlit application entry point."""
    # Sidebar inputs
    customer_data = render_sidebar_inputs()

    # Tabs
    tab1, tab2 = st.tabs(["🎯 Risk Scoring", "📊 Global Insights"])

    with tab1:
        render_risk_scoring_tab(customer_data)

    with tab2:
        render_global_insights_tab()

    # Footer
    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; color: #6c757d; font-size: 0.85rem;'>"
        "Built with XGBoost · SHAP · FastAPI · Streamlit | "
        "Customer Churn Prediction with Explainable AI"
        "</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
