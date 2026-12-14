"""Evaluation metrics, model selection, and visual reports for churn models."""

from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> Dict[str, Any]:
    """Compute standard binary classification metrics for churn prediction (1 = Yes)."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "confusion_matrix": cm,
    }


def build_comparison_table(results: List[Dict[str, Any]]) -> pd.DataFrame:
    """Build a single comparison DataFrame ordered by churn recall, F1, and ROC-AUC."""
    columns = [
        "model_name",
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
        "tn",
        "fp",
        "fn",
        "tp",
    ]
    rows = [{col: item[col] for col in columns} for item in results]
    df = pd.DataFrame(rows)
    return df.sort_values(
        by=["recall", "f1_score", "roc_auc"],
        ascending=[False, False, False],
    ).reset_index(drop=True)


def select_best_model(
    results_df: pd.DataFrame,
    min_precision: float = 0.45,
    min_f1: float = 0.55,
) -> Tuple[Dict[str, Any], str]:
    """Select the best model from actual test results, prioritizing churn recall.

    To avoid picking a model that achieves high recall by flagging almost every
    customer as churn, candidates must meet minimum precision and F1 thresholds
    (falling back to all candidates only if none meet the thresholds). Among
    qualifying candidates, models are ranked by Recall first, then F1-score and
    ROC-AUC.
    """
    if results_df.empty:
        raise ValueError("Cannot select a best model from an empty results table.")

    qualified = results_df[
        (results_df["precision"] >= min_precision) & (results_df["f1_score"] >= min_f1)
    ]

    if qualified.empty:
        ranked = results_df.sort_values(
            by=["recall", "f1_score", "roc_auc"],
            ascending=[False, False, False],
        )
        threshold_note = (
            "No candidate met the minimum precision/F1 filter; selected highest-recall model overall."
        )
    else:
        ranked = qualified.sort_values(
            by=["recall", "f1_score", "roc_auc"],
            ascending=[False, False, False],
        )
        threshold_note = (
            f"Filtered candidates with precision >= {min_precision:.2f} and F1 >= {min_f1:.2f}, "
            "then selected the highest churn recall (with F1-score and ROC-AUC as tie-breakers)."
        )

    best_row = ranked.iloc[0].to_dict()
    return best_row, threshold_note


def plot_model_comparison(results_df: pd.DataFrame, output_path: Path) -> Path:
    """Save a grouped bar chart comparing accuracy, precision, recall, F1, and ROC-AUC."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set_theme(style="whitegrid")
    metrics_to_plot = ["recall", "precision", "f1_score", "roc_auc", "accuracy"]
    melted = results_df.melt(
        id_vars="model_name",
        value_vars=metrics_to_plot,
        var_name="Metric",
        value_name="Score",
    )
    metric_labels = {
        "recall": "Recall (Churn)",
        "precision": "Precision (Churn)",
        "f1_score": "F1-Score",
        "roc_auc": "ROC-AUC",
        "accuracy": "Accuracy",
    }
    melted["Metric"] = melted["Metric"].map(metric_labels)

    fig, ax = plt.subplots(figsize=(13, 6.5))
    sns.barplot(
        data=melted,
        x="model_name",
        y="Score",
        hue="Metric",
        palette="Set2",
        edgecolor="black",
        linewidth=0.5,
        ax=ax,
    )

    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=7.5, padding=2, rotation=90)

    ax.set_title("Model Comparison on Stratified Holdout Test Set", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Model", fontsize=11)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_ylim(0, 1.08)
    ax.tick_params(axis="x", rotation=18)
    ax.legend(title="Metric", bbox_to_anchor=(1.01, 1), loc="upper left")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_roc_curves(
    roc_inputs: Dict[str, Tuple[np.ndarray, np.ndarray, float]],
    output_path: Path,
) -> Path:
    """Save ROC curves comparing all evaluated models on the test set."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(8.5, 6.5))

    for model_name, (y_true, y_prob, auc_val) in roc_inputs.items():
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        ax.plot(fpr, tpr, linewidth=2, label=f"{model_name} (AUC = {auc_val:.4f})")

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1.2, label="Random Baseline (AUC = 0.50)")
    ax.set_title("ROC Curves on Test Set", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate (Churn Recall)", fontsize=11)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.legend(loc="lower right", fontsize=8.5)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_confusion_matrices(
    confusion_matrices: Dict[str, np.ndarray],
    output_path: Path,
) -> Path:
    """Save a grid of annotated confusion matrices for all evaluated models."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set_theme(style="white")
    n_models = len(confusion_matrices)
    ncols = 2
    nrows = int(np.ceil(n_models / ncols))

    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(11, 4.2 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()

    labels = ["No (0)", "Yes (1)"]
    for idx, (model_name, cm) in enumerate(confusion_matrices.items()):
        ax = axes_flat[idx]
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=labels,
            yticklabels=labels,
            linewidths=0.6,
            linecolor="gray",
            ax=ax,
        )
        ax.set_title(model_name, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Predicted Label", fontsize=9.5)
        ax.set_ylabel("Actual Label", fontsize=9.5)

    # Hide any unused subplot slots
    for j in range(n_models, len(axes_flat)):
        axes_flat[j].axis("off")

    fig.suptitle("Confusion Matrices on Test Set", fontsize=13.5, fontweight="bold", y=1.01)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path
