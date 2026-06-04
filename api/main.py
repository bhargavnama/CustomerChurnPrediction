"""
FastAPI Backend for Customer Churn Prediction with Explainable AI.

Endpoints:
    POST /predict  — Predict churn probability for a customer
    POST /explain  — Get SHAP explanation for a customer's prediction
    GET  /health   — Health check endpoint

Usage:
    uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
"""

from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from api.schemas import (
    CustomerFeatures,
    ExplainResponse,
    HealthResponse,
    PredictResponse,
    TopFeature,
)
from api.utils import (
    generate_shap_explanation,
    load_feature_names,
    load_model,
    load_threshold,
    run_inference,
)


# ──────────────────────────────────────────────
# Lifespan: load model on startup
# ──────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Load the model and preprocessor on application startup.

    Yields:
        None — model is loaded into global state in api.utils.
    """
    print("🚀 Starting up — loading model and feature names...")
    try:
        load_model()
        load_feature_names()
        load_threshold()
        print("✓ Model and feature names loaded successfully.")
    except FileNotFoundError as e:
        print(f"⚠ Warning: {e}")
        print("  The API will fail on prediction requests until the model is trained.")
    yield
    print("🛑 Shutting down...")


# ──────────────────────────────────────────────
# FastAPI App
# ──────────────────────────────────────────────

app = FastAPI(
    title="Customer Churn Prediction API",
    description=(
        "Predict customer churn probability and get SHAP-based explanations "
        "for individual predictions. Built with XGBoost and SHAP TreeExplainer."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware — allow all origins for development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ──────────────────────────────────────────────
# Endpoints
# ──────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check() -> HealthResponse:
    """Health check endpoint.

    Returns:
        HealthResponse with service status, model type, and version.
    """
    return HealthResponse(status="ok", model="xgboost", version="1.0")


@app.post("/predict", response_model=PredictResponse, tags=["Prediction"])
async def predict_churn(customer: CustomerFeatures) -> PredictResponse:
    """Predict churn probability for a customer.

    Accepts customer feature JSON and returns:
    - Churn probability (0.0 to 1.0)
    - Churn label (Churn / No Churn)
    - Risk level (Low / Medium / High)

    Args:
        customer: CustomerFeatures Pydantic model with all customer attributes.

    Returns:
        PredictResponse with prediction results.

    Raises:
        HTTPException: 500 if prediction fails.
    """
    try:
        # Convert Pydantic model to dict (exclude customerID for prediction)
        features = customer.model_dump(exclude={"customerID"})

        result = run_inference(features)

        return PredictResponse(
            customer_id=customer.customerID,
            churn_probability=result["churn_probability"],
            churn_label=result["churn_label"],
            risk_level=result["risk_level"],
        )
    except FileNotFoundError as e:
        raise HTTPException(
            status_code=503,
            detail=f"Model not loaded: {str(e)}",
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}",
        )


@app.post("/explain", response_model=ExplainResponse, tags=["Explainability"])
async def explain_prediction(customer: CustomerFeatures) -> ExplainResponse:
    """Get SHAP explanation for a customer's churn prediction.

    Accepts customer feature JSON and returns:
    - SHAP values for all features
    - Base64-encoded waterfall plot
    - Top-3 contributing features

    Args:
        customer: CustomerFeatures Pydantic model with all customer attributes.

    Returns:
        ExplainResponse with SHAP values and waterfall plot.

    Raises:
        HTTPException: 500 if explanation generation fails.
    """
    try:
        features = customer.model_dump(exclude={"customerID"})

        result = generate_shap_explanation(features)

        top_features = [
            TopFeature(
                feature=f["feature"],
                shap_value=f["shap_value"],
                direction=f["direction"],
            )
            for f in result["top_features"]
        ]

        return ExplainResponse(
            shap_values=result["shap_values"],
            waterfall_plot_b64=result["waterfall_plot_b64"],
            top_features=top_features,
            base_value=result["base_value"],
            prediction=result["prediction"],
        )
    except FileNotFoundError as e:
        raise HTTPException(
            status_code=503,
            detail=f"Model not loaded: {str(e)}",
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Explanation generation failed: {str(e)}",
        )
