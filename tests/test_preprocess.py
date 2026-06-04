"""
Tests for the preprocessing and feature engineering pipeline.

Tests cover:
    - TotalCharges cleaning (blank strings → float)
    - Binary encoding (Yes/No → 1/0)
    - All 14 engineered features exist and have correct types
    - Output shapes and no NaN values
    - Single customer preprocessing for inference
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocess import (
    ENGINEERED_FEATURES,
    clean_data,
    engineer_features,
    load_and_preprocess,
    preprocess_single_customer,
)


# ──────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────

@pytest.fixture
def sample_raw_df() -> pd.DataFrame:
    """Create a minimal sample DataFrame mimicking the raw Telco dataset."""
    return pd.DataFrame({
        "customerID": ["0001", "0002", "0003", "0004", "0005"],
        "gender": ["Male", "Female", "Male", "Female", "Male"],
        "SeniorCitizen": [0, 0, 1, 0, 1],
        "Partner": ["Yes", "No", "No", "Yes", "No"],
        "Dependents": ["No", "No", "Yes", "No", "No"],
        "tenure": [1, 34, 2, 45, 72],
        "PhoneService": ["No", "Yes", "Yes", "Yes", "Yes"],
        "MultipleLines": ["No phone service", "No", "No", "Yes", "Yes"],
        "InternetService": ["DSL", "DSL", "Fiber optic", "No", "Fiber optic"],
        "OnlineSecurity": ["No", "Yes", "No", "No internet service", "Yes"],
        "OnlineBackup": ["Yes", "No", "No", "No internet service", "No"],
        "DeviceProtection": ["No", "Yes", "No", "No internet service", "Yes"],
        "TechSupport": ["No", "Yes", "No", "No internet service", "No"],
        "StreamingTV": ["No", "No", "Yes", "No internet service", "Yes"],
        "StreamingMovies": ["No", "No", "No", "No internet service", "Yes"],
        "Contract": ["Month-to-month", "One year", "Month-to-month", "Two year", "Two year"],
        "PaperlessBilling": ["Yes", "No", "Yes", "No", "Yes"],
        "PaymentMethod": [
            "Electronic check", "Mailed check",
            "Electronic check", "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
        "MonthlyCharges": [29.85, 56.95, 53.85, 42.30, 104.80],
        "TotalCharges": ["29.85", "1889.5", " ", "1840.75", "7544.6"],  # Note blank string
        "Churn": ["No", "No", "Yes", "No", "No"],
    })


@pytest.fixture
def cleaned_df(sample_raw_df: pd.DataFrame) -> pd.DataFrame:
    """Clean the sample DataFrame."""
    return clean_data(sample_raw_df)


@pytest.fixture
def engineered_df(cleaned_df: pd.DataFrame) -> pd.DataFrame:
    """Apply feature engineering to the cleaned DataFrame."""
    return engineer_features(cleaned_df)


# ──────────────────────────────────────────────
# Tests: Data Cleaning
# ──────────────────────────────────────────────

class TestCleanData:
    """Tests for the clean_data function."""

    def test_customer_id_dropped(self, cleaned_df: pd.DataFrame) -> None:
        """customerID column should be dropped."""
        assert "customerID" not in cleaned_df.columns

    def test_total_charges_numeric(self, cleaned_df: pd.DataFrame) -> None:
        """TotalCharges should be numeric after cleaning."""
        assert cleaned_df["TotalCharges"].dtype in [np.float64, np.float32]

    def test_total_charges_no_nan(self, cleaned_df: pd.DataFrame) -> None:
        """TotalCharges should have no NaN values (blanks → 0.0)."""
        assert cleaned_df["TotalCharges"].isna().sum() == 0

    def test_blank_total_charges_filled(self, cleaned_df: pd.DataFrame) -> None:
        """Blank TotalCharges should be filled with 0.0."""
        # Row index 2 had blank TotalCharges in raw data
        assert cleaned_df.iloc[2]["TotalCharges"] == 0.0

    def test_churn_binary(self, cleaned_df: pd.DataFrame) -> None:
        """Churn column should be binary (0/1)."""
        assert set(cleaned_df["Churn"].unique()).issubset({0, 1})

    def test_binary_columns_encoded(self, cleaned_df: pd.DataFrame) -> None:
        """Binary columns should contain only 0 and 1."""
        binary_cols = ["Partner", "Dependents", "PhoneService", "PaperlessBilling"]
        for col in binary_cols:
            if col in cleaned_df.columns:
                assert set(cleaned_df[col].unique()).issubset({0, 1}), \
                    f"{col} has values: {cleaned_df[col].unique()}"

    def test_contract_ordinal(self, cleaned_df: pd.DataFrame) -> None:
        """Contract should be ordinal encoded (0, 1, 2)."""
        assert set(cleaned_df["Contract"].unique()).issubset({0, 1, 2})

    def test_internet_service_ordinal(self, cleaned_df: pd.DataFrame) -> None:
        """InternetService should be ordinal encoded (0, 1, 2)."""
        assert set(cleaned_df["InternetService"].unique()).issubset({0, 1, 2})

    def test_gender_binary(self, cleaned_df: pd.DataFrame) -> None:
        """Gender should be binary (0/1)."""
        assert set(cleaned_df["gender"].unique()).issubset({0, 1})

    def test_no_nan_values(self, cleaned_df: pd.DataFrame) -> None:
        """Cleaned data should have no NaN values."""
        assert cleaned_df.isna().sum().sum() == 0

    def test_row_count_preserved(
        self, sample_raw_df: pd.DataFrame, cleaned_df: pd.DataFrame
    ) -> None:
        """Number of rows should be preserved after cleaning."""
        assert len(cleaned_df) == len(sample_raw_df)


# ──────────────────────────────────────────────
# Tests: Feature Engineering
# ──────────────────────────────────────────────

class TestEngineerFeatures:
    """Tests for the engineer_features function."""

    def test_all_14_features_present(self, engineered_df: pd.DataFrame) -> None:
        """All 14 engineered features should be present in the DataFrame."""
        for feature in ENGINEERED_FEATURES:
            assert feature in engineered_df.columns, \
                f"Missing engineered feature: {feature}"

    def test_engineered_feature_count(self) -> None:
        """The ENGINEERED_FEATURES list should contain exactly 14 features."""
        assert len(ENGINEERED_FEATURES) == 14

    def test_tenure_quartile_values(self, engineered_df: pd.DataFrame) -> None:
        """tenure_quartile should have values in {0, 1, 2, 3}."""
        assert set(engineered_df["tenure_quartile"].unique()).issubset({0, 1, 2, 3})

    def test_monthly_to_total_ratio_positive(self, engineered_df: pd.DataFrame) -> None:
        """monthly_to_total_ratio should be non-negative."""
        assert (engineered_df["monthly_to_total_ratio"] >= 0).all()

    def test_has_streaming_binary(self, engineered_df: pd.DataFrame) -> None:
        """has_streaming should be binary (0/1)."""
        assert set(engineered_df["has_streaming"].unique()).issubset({0, 1})

    def test_num_addon_services_range(self, engineered_df: pd.DataFrame) -> None:
        """num_addon_services should be between 0 and 6."""
        assert engineered_df["num_addon_services"].between(0, 6).all()

    def test_high_value_flag_binary(self, engineered_df: pd.DataFrame) -> None:
        """high_value_flag should be binary (0/1)."""
        assert set(engineered_df["high_value_flag"].unique()).issubset({0, 1})

    def test_is_new_customer_binary(self, engineered_df: pd.DataFrame) -> None:
        """is_new_customer should be binary (0/1)."""
        assert set(engineered_df["is_new_customer"].unique()).issubset({0, 1})

    def test_auto_payment_binary(self, engineered_df: pd.DataFrame) -> None:
        """auto_payment should be binary (0/1)."""
        assert set(engineered_df["auto_payment"].unique()).issubset({0, 1})

    def test_senior_alone_binary(self, engineered_df: pd.DataFrame) -> None:
        """senior_alone should be binary (0/1)."""
        assert set(engineered_df["senior_alone"].unique()).issubset({0, 1})

    def test_monthly_charge_bucket_values(self, engineered_df: pd.DataFrame) -> None:
        """monthly_charge_bucket should have values in {0, 1, 2, 3}."""
        assert set(engineered_df["monthly_charge_bucket"].unique()).issubset({0, 1, 2, 3})

    def test_no_nan_after_engineering(self, engineered_df: pd.DataFrame) -> None:
        """No NaN values should be introduced by feature engineering."""
        assert engineered_df.isna().sum().sum() == 0

    def test_row_count_preserved(
        self, cleaned_df: pd.DataFrame, engineered_df: pd.DataFrame
    ) -> None:
        """Number of rows should be preserved after feature engineering."""
        assert len(engineered_df) == len(cleaned_df)


# ──────────────────────────────────────────────
# Tests: Single Customer Preprocessing
# ──────────────────────────────────────────────

class TestPreprocessSingleCustomer:
    """Tests for the preprocess_single_customer function."""

    def test_single_customer_returns_dataframe(self) -> None:
        """preprocess_single_customer should return a DataFrame."""
        customer = {
            "gender": "Male",
            "SeniorCitizen": 0,
            "Partner": "No",
            "Dependents": "No",
            "tenure": 12,
            "PhoneService": "Yes",
            "MultipleLines": "No",
            "InternetService": "Fiber optic",
            "OnlineSecurity": "No",
            "OnlineBackup": "No",
            "DeviceProtection": "No",
            "TechSupport": "No",
            "StreamingTV": "No",
            "StreamingMovies": "No",
            "Contract": "Month-to-month",
            "PaperlessBilling": "Yes",
            "PaymentMethod": "Electronic check",
            "MonthlyCharges": 70.35,
            "TotalCharges": 844.2,
        }
        result = preprocess_single_customer(customer)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 1

    def test_single_customer_has_engineered_features(self) -> None:
        """Single customer output should include engineered features."""
        customer = {
            "gender": "Female",
            "SeniorCitizen": 1,
            "Partner": "Yes",
            "Dependents": "No",
            "tenure": 50,
            "PhoneService": "Yes",
            "MultipleLines": "Yes",
            "InternetService": "DSL",
            "OnlineSecurity": "Yes",
            "OnlineBackup": "Yes",
            "DeviceProtection": "Yes",
            "TechSupport": "Yes",
            "StreamingTV": "Yes",
            "StreamingMovies": "Yes",
            "Contract": "Two year",
            "PaperlessBilling": "No",
            "PaymentMethod": "Credit card (automatic)",
            "MonthlyCharges": 95.50,
            "TotalCharges": 4775.0,
        }
        result = preprocess_single_customer(customer)
        for feat in ENGINEERED_FEATURES:
            assert feat in result.columns, f"Missing feature: {feat}"

    def test_single_customer_no_churn_column(self) -> None:
        """Single customer output should not contain the Churn target column."""
        customer = {
            "gender": "Male",
            "SeniorCitizen": 0,
            "Partner": "No",
            "Dependents": "No",
            "tenure": 1,
            "PhoneService": "Yes",
            "MultipleLines": "No",
            "InternetService": "No",
            "OnlineSecurity": "No internet service",
            "OnlineBackup": "No internet service",
            "DeviceProtection": "No internet service",
            "TechSupport": "No internet service",
            "StreamingTV": "No internet service",
            "StreamingMovies": "No internet service",
            "Contract": "Month-to-month",
            "PaperlessBilling": "Yes",
            "PaymentMethod": "Mailed check",
            "MonthlyCharges": 20.05,
            "TotalCharges": 20.05,
            "Churn": "Yes",  # Should be dropped
        }
        result = preprocess_single_customer(customer)
        assert "Churn" not in result.columns
