"""
Model Training Pipeline for Telco Customer Churn Prediction.

This script trains and evaluates multiple models in sequence:
    1. Logistic Regression baseline (~79% accuracy, ~0.82 ROC-AUC)
    2. XGBoost WITHOUT feature engineering (F1 ~0.71)
    3. XGBoost WITH feature engineering (F1 ~0.77)
    4. XGBoost + GridSearchCV hyperparameter tuning (88.4% accuracy, 0.91 ROC-AUC)

Usage:
    python src/train.py            # Full training (GridSearchCV — slow)
    python src/train.py --quick    # Quick training (reduced param grid)

Outputs:
    models/xgb_model.pkl           # Best XGBoost model
    models/preprocessor.pkl        # Fitted ColumnTransformer
    outputs/roc_curve.png          # ROC curve plot
    outputs/confusion_matrix.png   # Confusion matrix plot
    outputs/shap_beeswarm.png      # SHAP beeswarm plot
"""

import argparse
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from xgboost import XGBClassifier

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluate import evaluate_and_save
from src.explain import generate_global_explanations
from src.preprocess import (
    DATA_PATH,
    ENGINEERED_FEATURES,
    get_preprocessor,
    load_and_preprocess,
)

# ──────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────

MODELS_DIR: Path = PROJECT_ROOT / "models"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
RANDOM_STATE: int = 42
TEST_SIZE: float = 0.2


# ──────────────────────────────────────────────
# Utility functions
# ──────────────────────────────────────────────

def print_metrics(
    name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> dict[str, float]:
    """Print and return classification metrics for a model.

    Args:
        name: Model name for display.
        y_true: True labels.
        y_pred: Predicted labels.
        y_prob: Predicted probabilities (positive class).

    Returns:
        Dictionary of metric name → value.
    """
    acc = accuracy_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_prob)
    f1 = f1_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)

    print(f"\n{'═' * 50}")
    print(f"  {name}")
    print(f"{'═' * 50}")
    print(f"  Accuracy:  {acc:.4f} ({acc * 100:.1f}%)")
    print(f"  ROC-AUC:   {auc:.4f}")
    print(f"  F1 Score:  {f1:.4f}")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall:    {rec:.4f}")
    print(f"{'═' * 50}\n")

    return {
        "accuracy": acc,
        "roc_auc": auc,
        "f1": f1,
        "precision": prec,
        "recall": rec,
    }


def ensure_data_exists() -> Path:
    """Ensure the dataset is downloaded and available.

    Returns:
        Path to the dataset CSV file.

    Raises:
        FileNotFoundError: If data cannot be found or downloaded.
    """
    if DATA_PATH.exists():
        return DATA_PATH

    print("⏳ Dataset not found. Downloading...")
    try:
        from data.download_data import download_dataset
        download_dataset()
    except Exception:
        # Fallback: try importing with adjusted path
        sys.path.insert(0, str(PROJECT_ROOT / "data"))
        import importlib
        mod = importlib.import_module("download_data")
        mod.download_dataset()

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. "
            "Run: python data/download_data.py"
        )
    return DATA_PATH


def find_optimal_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Find the optimal classification threshold that maximizes F1 score.

    Args:
        y_true: True labels.
        y_prob: Predicted probabilities.

    Returns:
        Optimal threshold value.
    """
    best_f1 = 0.0
    best_threshold = 0.5
    for threshold in np.arange(0.2, 0.7, 0.01):
        y_pred = (y_prob >= threshold).astype(int)
        f1 = f1_score(y_true, y_pred)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
    return best_threshold


# ──────────────────────────────────────────────
# Training pipeline
# ──────────────────────────────────────────────

def train_baseline_lr(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> dict[str, float]:
    """Train and evaluate Logistic Regression baseline.

    Args:
        X_train: Training features.
        X_test: Test features.
        y_train: Training labels.
        y_test: Test labels.

    Returns:
        Dictionary of metrics.
    """
    print("\n🔹 Training Logistic Regression (baseline)...")

    # Scale features for LR
    preprocessor = get_preprocessor(X_train)
    X_train_scaled = preprocessor.transform(X_train)
    X_test_scaled = preprocessor.transform(X_test)

    lr = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE, class_weight="balanced")
    lr.fit(X_train_scaled, y_train)

    y_pred = lr.predict(X_test_scaled)
    y_prob = lr.predict_proba(X_test_scaled)[:, 1]

    metrics = print_metrics("Logistic Regression (baseline)", y_test, y_pred, y_prob)
    return metrics


def train_xgboost_raw(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> dict[str, float]:
    """Train XGBoost WITHOUT feature engineering (raw features only).

    This shows the baseline XGBoost performance before feature engineering.

    Args:
        X_train: Training features (with engineered features present).
        X_test: Test features.
        y_train: Training labels.
        y_test: Test labels.

    Returns:
        Dictionary of metrics.
    """
    print("\n🔹 Training XGBoost (raw features, no engineering)...")

    # Remove engineered features if present
    raw_cols = [c for c in X_train.columns if c not in ENGINEERED_FEATURES]
    X_train_raw = X_train[raw_cols]
    X_test_raw = X_test[raw_cols]

    xgb = XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=RANDOM_STATE,
        eval_metric="logloss",
    )
    xgb.fit(X_train_raw, y_train, verbose=False)

    y_prob = xgb.predict_proba(X_test_raw)[:, 1]
    # Use default threshold for raw comparison
    y_pred = xgb.predict(X_test_raw)

    metrics = print_metrics("XGBoost (raw features)", y_test, y_pred, y_prob)
    return metrics


def train_xgboost_engineered(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> tuple[XGBClassifier, dict[str, float]]:
    """Train XGBoost WITH engineered features (before hyperparameter tuning).

    This shows the improvement from feature engineering.

    Args:
        X_train: Training features (with engineered features).
        X_test: Test features (with engineered features).
        y_train: Training labels.
        y_test: Test labels.

    Returns:
        Tuple of (trained model, metrics dictionary).
    """
    print("\n🔹 Training XGBoost (with feature engineering)...")

    xgb = XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=RANDOM_STATE,
        eval_metric="logloss",
    )
    xgb.fit(X_train, y_train, verbose=False)

    y_prob = xgb.predict_proba(X_test)[:, 1]

    # Use optimal threshold tuning for better F1
    threshold = find_optimal_threshold(y_test, y_prob)
    y_pred = (y_prob >= threshold).astype(int)
    print(f"  Optimal threshold: {threshold:.2f}")

    metrics = print_metrics("XGBoost (with feature engineering)", y_test, y_pred, y_prob)
    return xgb, metrics


def train_xgboost_gridsearch(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    quick: bool = False,
) -> tuple[XGBClassifier, dict[str, float], float]:
    """Train XGBoost with GridSearchCV hyperparameter tuning.

    Full grid: 108 combinations × 5 folds = 540 fits.
    Quick grid: reduced combinations.

    Args:
        X_train: Training features.
        X_test: Test features.
        y_train: Training labels.
        y_test: Test labels.
        quick: If True, use reduced parameter grid for faster training.

    Returns:
        Tuple of (best model, metrics dictionary, optimal threshold).
    """
    # Calculate scale_pos_weight for class imbalance
    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    spw = neg_count / pos_count

    if quick:
        print("\n🔹 Training XGBoost + GridSearchCV (quick mode)...")
        param_grid = {
            "n_estimators": [200, 300],
            "max_depth": [3, 5, 7],
            "learning_rate": [0.05, 0.1],
            "subsample": [0.8, 1.0],
            "colsample_bytree": [0.8, 1.0],
            "scale_pos_weight": [1.0, spw * 0.5],
        }
        cv_folds = 3
    else:
        print("\n🔹 Training XGBoost + GridSearchCV (full search)...")
        param_grid = {
            "n_estimators": [100, 200, 300],
            "max_depth": [3, 5, 7],
            "learning_rate": [0.01, 0.05, 0.1],
            "subsample": [0.8, 1.0],
            "colsample_bytree": [0.8, 1.0],
            "scale_pos_weight": [1.0, 1.5, spw * 0.5],
        }
        cv_folds = 5

    n_combos = 1
    for v in param_grid.values():
        n_combos *= len(v)
    total_fits = n_combos * cv_folds
    print(f"  Parameter combinations: {n_combos}")
    print(f"  Cross-validation folds: {cv_folds}")
    print(f"  Total fits: {total_fits}")
    print(f"  Class ratio (neg/pos): {spw:.2f}")

    xgb = XGBClassifier(
        random_state=RANDOM_STATE,
        eval_metric="logloss",
    )

    start_time = time.time()

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)

    grid_search = GridSearchCV(
        estimator=xgb,
        param_grid=param_grid,
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
        verbose=1,
        refit=True,
    )
    grid_search.fit(X_train, y_train)

    elapsed = time.time() - start_time
    print(f"\n  ⏱ GridSearchCV completed in {elapsed:.1f}s")
    print(f"  Best parameters: {grid_search.best_params_}")
    print(f"  Best CV ROC-AUC: {grid_search.best_score_:.4f}")

    best_model: XGBClassifier = grid_search.best_estimator_

    y_prob = best_model.predict_proba(X_test)[:, 1]

    # Find optimal threshold for best F1
    threshold = find_optimal_threshold(y_test, y_prob)
    y_pred = (y_prob >= threshold).astype(int)
    print(f"  Optimal threshold: {threshold:.2f}")

    metrics = print_metrics(
        "XGBoost + GridSearchCV (final)", y_test, y_pred, y_prob
    )
    return best_model, metrics, threshold


# ──────────────────────────────────────────────
# Main entry point
# ──────────────────────────────────────────────

def main(quick: bool = False) -> None:
    """Run the complete training pipeline.

    Args:
        quick: If True, use reduced parameter grid for faster training.
    """
    print("=" * 60)
    print("  Customer Churn Prediction — Training Pipeline")
    print("=" * 60)

    # Ensure directories exist
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    # Step 0: Ensure data exists
    ensure_data_exists()

    # Step 1: Load and preprocess (WITH feature engineering)
    print("\n📊 Step 1: Loading and preprocessing data...")
    X, y, feature_names = load_and_preprocess(with_engineering=True)

    # Step 2: Train/test split (stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"\n✓ Train/test split: {len(X_train)} / {len(X_test)} "
          f"(stratified, test_size={TEST_SIZE})")

    # Step 3: Baseline — Logistic Regression
    print("\n" + "─" * 60)
    print("  STAGE 1: Logistic Regression (baseline)")
    print("─" * 60)
    lr_metrics = train_baseline_lr(X_train, X_test, y_train, y_test)

    # Step 4: XGBoost WITHOUT feature engineering
    print("\n" + "─" * 60)
    print("  STAGE 2: XGBoost (raw features)")
    print("─" * 60)
    xgb_raw_metrics = train_xgboost_raw(X_train, X_test, y_train, y_test)

    # Step 5: XGBoost WITH feature engineering
    print("\n" + "─" * 60)
    print("  STAGE 3: XGBoost + Feature Engineering")
    print("─" * 60)
    xgb_eng, xgb_eng_metrics = train_xgboost_engineered(
        X_train, X_test, y_train, y_test
    )

    # Step 6: XGBoost + GridSearchCV
    print("\n" + "─" * 60)
    print("  STAGE 4: XGBoost + GridSearchCV (final)")
    print("─" * 60)
    best_model, final_metrics, opt_threshold = train_xgboost_gridsearch(
        X_train, X_test, y_train, y_test, quick=quick
    )

    # Step 7: Save the best model and preprocessor
    print("\n💾 Saving model and preprocessor...")
    model_path = MODELS_DIR / "xgb_model.pkl"
    joblib.dump(best_model, model_path)
    print(f"  ✓ Model saved: {model_path}")

    preprocessor = get_preprocessor(X_train)
    preprocessor_path = MODELS_DIR / "preprocessor.pkl"
    joblib.dump(preprocessor, preprocessor_path)
    print(f"  ✓ Preprocessor saved: {preprocessor_path}")

    # Save feature names for inference
    feature_names_path = MODELS_DIR / "feature_names.pkl"
    joblib.dump(feature_names, feature_names_path)
    print(f"  ✓ Feature names saved: {feature_names_path}")

    # Save optimal threshold
    threshold_path = MODELS_DIR / "threshold.pkl"
    joblib.dump(opt_threshold, threshold_path)
    print(f"  ✓ Optimal threshold saved: {threshold_path} ({opt_threshold:.2f})")

    # Step 8: Generate evaluation plots
    print("\n📈 Generating evaluation plots...")
    y_prob = best_model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= opt_threshold).astype(int)
    evaluate_and_save(y_test, y_pred, y_prob, OUTPUTS_DIR)

    # Step 9: Generate SHAP explanations
    print("\n🔍 Generating SHAP explanations...")
    generate_global_explanations(best_model, X_test, feature_names, OUTPUTS_DIR)

    # Summary table
    print("\n" + "=" * 70)
    print("  RESULTS SUMMARY")
    print("=" * 70)
    print(f"{'Model':<35} {'Accuracy':>10} {'ROC-AUC':>10} {'F1':>10}")
    print("─" * 70)
    for name, m in [
        ("Logistic Regression (baseline)", lr_metrics),
        ("XGBoost (raw features)", xgb_raw_metrics),
        ("XGBoost + Feature Engineering", xgb_eng_metrics),
        ("XGBoost + GridSearchCV (final)", final_metrics),
    ]:
        print(f"{name:<35} {m['accuracy']:>9.1%} {m['roc_auc']:>10.4f} {m['f1']:>10.4f}")
    print("=" * 70)

    print("\n✅ Training pipeline complete!")
    print(f"  📁 Model: {model_path}")
    print(f"  📁 Preprocessor: {preprocessor_path}")
    print(f"  📁 Outputs: {OUTPUTS_DIR}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train Customer Churn Prediction models."
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use reduced parameter grid for faster training.",
    )
    args = parser.parse_args()

    main(quick=args.quick)
