"""
Model Evaluation Module for Telco Customer Churn Prediction.

Generates evaluation metrics and visualizations:
    - Classification report (printed to console)
    - ROC curve (saved as outputs/roc_curve.png)
    - Confusion matrix (saved as outputs/confusion_matrix.png)
"""

from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for saving plots

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)


# ──────────────────────────────────────────────
# Evaluation functions
# ──────────────────────────────────────────────

def print_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> str:
    """Print and return the sklearn classification report.

    Args:
        y_true: True labels.
        y_pred: Predicted labels.

    Returns:
        Classification report string.
    """
    report = classification_report(
        y_true, y_pred,
        target_names=["No Churn (0)", "Churn (1)"],
    )
    print("\n📋 Classification Report:")
    print(report)
    return report


def plot_roc_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    output_path: Path,
) -> Path:
    """Plot and save the ROC curve.

    Args:
        y_true: True labels.
        y_prob: Predicted probabilities for the positive class.
        output_path: Directory to save the plot.

    Returns:
        Path to the saved ROC curve image.
    """
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc_score = roc_auc_score(y_true, y_prob)

    fig, ax = plt.subplots(figsize=(8, 6))

    # Plot ROC curve
    ax.plot(
        fpr, tpr,
        color="#2196F3",
        linewidth=2.5,
        label=f"XGBoost (AUC = {auc_score:.4f})",
    )

    # Plot diagonal reference line
    ax.plot(
        [0, 1], [0, 1],
        color="#9E9E9E",
        linewidth=1.5,
        linestyle="--",
        label="Random (AUC = 0.50)",
    )

    # Fill area under curve
    ax.fill_between(fpr, tpr, alpha=0.15, color="#2196F3")

    ax.set_xlabel("False Positive Rate", fontsize=13)
    ax.set_ylabel("True Positive Rate", fontsize=13)
    ax.set_title("ROC Curve — Customer Churn Prediction", fontsize=15, fontweight="bold")
    ax.legend(loc="lower right", fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([-0.01, 1.01])

    plt.tight_layout()
    save_path = output_path / "roc_curve.png"
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"  ✓ ROC curve saved: {save_path}")
    return save_path


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: Path,
) -> Path:
    """Plot and save the confusion matrix.

    Args:
        y_true: True labels.
        y_pred: Predicted labels.
        output_path: Directory to save the plot.

    Returns:
        Path to the saved confusion matrix image.
    """
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(7, 6))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Churn", "Churn"],
        yticklabels=["No Churn", "Churn"],
        ax=ax,
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"shrink": 0.8},
        annot_kws={"size": 16, "weight": "bold"},
    )

    ax.set_xlabel("Predicted Label", fontsize=13)
    ax.set_ylabel("True Label", fontsize=13)
    ax.set_title(
        "Confusion Matrix — Customer Churn Prediction",
        fontsize=15,
        fontweight="bold",
    )

    plt.tight_layout()
    save_path = output_path / "confusion_matrix.png"
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"  ✓ Confusion matrix saved: {save_path}")
    return save_path


# ──────────────────────────────────────────────
# Combined evaluation entrypoint
# ──────────────────────────────────────────────

def evaluate_and_save(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    output_path: Optional[Path] = None,
) -> dict[str, Path]:
    """Run full evaluation: print report and save all plots.

    Args:
        y_true: True labels.
        y_pred: Predicted labels.
        y_prob: Predicted probabilities for the positive class.
        output_path: Directory to save plots. Defaults to outputs/.

    Returns:
        Dictionary of plot name → file path.
    """
    if output_path is None:
        output_path = Path(__file__).resolve().parent.parent / "outputs"

    output_path.mkdir(parents=True, exist_ok=True)

    # Print classification report
    print_classification_report(y_true, y_pred)

    # Generate plots
    paths: dict[str, Path] = {}
    paths["roc_curve"] = plot_roc_curve(y_true, y_prob, output_path)
    paths["confusion_matrix"] = plot_confusion_matrix(y_true, y_pred, output_path)

    return paths
