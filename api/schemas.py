"""
Pydantic Schemas for the Customer Churn Prediction API.

Defines input/output models for the /predict and /explain endpoints.
All fields use sensible defaults based on the most common customer profile.
"""

from typing import Optional

from pydantic import BaseModel, Field


class CustomerFeatures(BaseModel):
    """Input schema for a customer's features.

    All fields correspond to the Telco Customer Churn dataset columns.
    Default values represent a typical customer profile for testing.
    """

    customerID: Optional[str] = Field(
        default=None,
        description="Customer ID (optional, not used for prediction).",
    )
    gender: str = Field(
        default="Male",
        description="Customer gender: Male or Female.",
    )
    SeniorCitizen: int = Field(
        default=0,
        description="Whether the customer is a senior citizen (1=Yes, 0=No).",
        ge=0, le=1,
    )
    Partner: str = Field(
        default="No",
        description="Whether the customer has a partner: Yes or No.",
    )
    Dependents: str = Field(
        default="No",
        description="Whether the customer has dependents: Yes or No.",
    )
    tenure: int = Field(
        default=12,
        description="Number of months the customer has stayed with the company.",
        ge=0,
    )
    PhoneService: str = Field(
        default="Yes",
        description="Whether the customer has phone service: Yes or No.",
    )
    MultipleLines: str = Field(
        default="No",
        description="Whether the customer has multiple lines: Yes, No, or No phone service.",
    )
    InternetService: str = Field(
        default="Fiber optic",
        description="Customer's internet service provider: DSL, Fiber optic, or No.",
    )
    OnlineSecurity: str = Field(
        default="No",
        description="Whether the customer has online security: Yes, No, or No internet service.",
    )
    OnlineBackup: str = Field(
        default="No",
        description="Whether the customer has online backup: Yes, No, or No internet service.",
    )
    DeviceProtection: str = Field(
        default="No",
        description="Whether the customer has device protection: Yes, No, or No internet service.",
    )
    TechSupport: str = Field(
        default="No",
        description="Whether the customer has tech support: Yes, No, or No internet service.",
    )
    StreamingTV: str = Field(
        default="No",
        description="Whether the customer has streaming TV: Yes, No, or No internet service.",
    )
    StreamingMovies: str = Field(
        default="No",
        description="Whether the customer has streaming movies: Yes, No, or No internet service.",
    )
    Contract: str = Field(
        default="Month-to-month",
        description="Customer's contract term: Month-to-month, One year, or Two year.",
    )
    PaperlessBilling: str = Field(
        default="Yes",
        description="Whether the customer has paperless billing: Yes or No.",
    )
    PaymentMethod: str = Field(
        default="Electronic check",
        description="Customer's payment method.",
    )
    MonthlyCharges: float = Field(
        default=70.35,
        description="The amount charged to the customer monthly.",
        ge=0,
    )
    TotalCharges: float = Field(
        default=844.2,
        description="The total amount charged to the customer.",
        ge=0,
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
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
                    "TotalCharges": 29.85,
                }
            ]
        }
    }


class PredictResponse(BaseModel):
    """Output schema for the /predict endpoint."""

    customer_id: Optional[str] = Field(
        default=None,
        description="Customer ID (echoed from input, if provided).",
    )
    churn_probability: float = Field(
        description="Probability of customer churning (0.0 to 1.0).",
    )
    churn_label: str = Field(
        description="Predicted churn label: 'Churn' or 'No Churn'.",
    )
    risk_level: str = Field(
        description="Risk classification: 'Low', 'Medium', or 'High'.",
    )


class TopFeature(BaseModel):
    """A single top contributing feature from SHAP analysis."""

    feature: str = Field(description="Feature name.")
    shap_value: float = Field(description="SHAP value for this feature.")
    direction: str = Field(
        description="Effect direction: 'increases' or 'decreases' churn risk.",
    )


class ExplainResponse(BaseModel):
    """Output schema for the /explain endpoint."""

    shap_values: dict[str, float] = Field(
        description="Dictionary of feature names to SHAP values.",
    )
    waterfall_plot_b64: str = Field(
        description="Base64-encoded PNG of the SHAP waterfall plot.",
    )
    top_features: list[TopFeature] = Field(
        description="Top-3 features driving the prediction.",
    )
    base_value: float = Field(
        description="SHAP base value (expected prediction).",
    )
    prediction: float = Field(
        description="Model's predicted churn probability.",
    )


class HealthResponse(BaseModel):
    """Output schema for the /health endpoint."""

    status: str = Field(default="ok", description="Service status.")
    model: str = Field(default="xgboost", description="Model type.")
    version: str = Field(default="1.0", description="API version.")
