"""Centralized dataset management, caching keys, validation, and custom evaluation."""

import gc
import hashlib
import logging
from pathlib import Path
import sys
from typing import Any, Dict, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

_CURRENT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _CURRENT_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.data_cleaning import get_cleaned_data_path
from src.evaluate import compute_classification_metrics
from src.inference import (
    DEFAULT_INFERENCE_CHUNK_SIZE,
    get_positive_class_index,
    predict_batch_customers,
)

logger = logging.getLogger("churn_analytics")
from src.inspect_dataset import get_project_root
from src.schema import TARGET_COLUMN, VALID_TARGET_VALUES
from src.train import RANDOM_STATE, prepare_train_test_split


DEFAULT_DATASET_NAME = "Default Dataset (cleaned_data.csv)"


def compute_dataframe_signature(df: pd.DataFrame, source_label: str = "") -> str:
    """Create a deterministic cache-invalidation signature for a DataFrame."""
    row_hashes = pd.util.hash_pandas_object(df, index=True).to_numpy().tobytes()
    h = hashlib.sha256()
    h.update(source_label.encode("utf-8"))
    h.update("|".join(str(c) for c in df.columns).encode("utf-8"))
    h.update(row_hashes)
    return h.hexdigest()


def check_valid_actual_target_labels(df: pd.DataFrame) -> Tuple[bool, str]:
    """Return True only when genuine non-empty 'Yes'/'No' Churn labels exist."""
    if df is None or df.empty or TARGET_COLUMN not in df.columns:
        return False, "No `Churn` target column present in this dataset."

    series = df[TARGET_COLUMN].dropna()
    if series.empty:
        return False, "The `Churn` column contains only missing values."

    normalized = set(series.astype(str).str.strip().unique().tolist())
    if not normalized.issubset(VALID_TARGET_VALUES):
        unexpected = sorted(normalized - VALID_TARGET_VALUES)
        return False, (
            f"The `Churn` column contains unsupported label(s): {unexpected}. "
            "Expected only 'Yes' and 'No'."
        )

    return True, "Valid actual `Churn` labels detected."


def evaluate_custom_dataset_against_actual(results_df: pd.DataFrame) -> Optional[Dict[str, Any]]:
    """Compute evaluation metrics against genuine actual Churn labels if available.

    Never mixes custom results with original holdout test metrics, and never
    treats predicted labels as actual labels.
    """
    has_valid, reason = check_valid_actual_target_labels(results_df)
    if not has_valid:
        return None

    eval_df = results_df.dropna(subset=[TARGET_COLUMN]).copy()
    y_true_str = eval_df[TARGET_COLUMN].astype(str).str.strip()
    y_true = (y_true_str == "Yes").astype(int).to_numpy()
    y_pred = (eval_df["Predicted_Churn"] == "Yes").astype(int).to_numpy()
    y_prob = eval_df["Churn_Probability"].to_numpy(dtype=float)

    unique_classes = set(np.unique(y_true).tolist())
    if len(unique_classes) < 2:
        # ROC-AUC is undefined when only one actual class exists
        tp = int(((y_true == 1) & (y_pred == 1)).sum())
        tn = int(((y_true == 0) & (y_pred == 0)).sum())
        fp = int(((y_true == 0) & (y_pred == 1)).sum())
        fn = int(((y_true == 1) & (y_pred == 0)).sum())
        total = len(y_true)
        acc = float((tp + tn) / total) if total > 0 else 0.0
        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float((2 * prec * rec) / (prec + rec)) if (prec + rec) > 0 else 0.0
        return {
            "evaluated_rows": total,
            "actual_yes_count": int((y_true == 1).sum()),
            "actual_no_count": int((y_true == 0).sum()),
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1_score": f1,
            "roc_auc": None,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
            "note": (
                f"{reason} Only one actual class is present in this subset, so ROC-AUC is undefined."
            ),
        }

    metrics = compute_classification_metrics(y_true, y_pred, y_prob)
    return {
        "evaluated_rows": len(y_true),
        "actual_yes_count": int((y_true == 1).sum()),
        "actual_no_count": int((y_true == 0).sum()),
        "accuracy": metrics["accuracy"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1_score": metrics["f1_score"],
        "roc_auc": metrics["roc_auc"],
        "tn": metrics["tn"],
        "fp": metrics["fp"],
        "fn": metrics["fn"],
        "tp": metrics["tp"],
        "note": reason,
    }


def process_dataset_bundle(
    model: Any,
    raw_df: pd.DataFrame,
    dataset_name: str,
    source_type: str,
    metadata: Optional[Dict[str, Any]] = None,
    low_threshold: float = 0.30,
    high_threshold: float = 0.60,
    dataset_key: Optional[str] = None,
    file_size_bytes: Optional[int] = None,
    chunk_size: int = DEFAULT_INFERENCE_CHUNK_SIZE,
) -> Dict[str, Any]:
    """Validate, score once with controlled batching, and build the centralized bundle."""
    if model is None:
        raise ValueError("Trained model pipeline is required to process the dataset.")

    try:
        batch_out = predict_batch_customers(
            model,
            raw_df,
            metadata=metadata,
            low_threshold=low_threshold,
            high_threshold=high_threshold,
            chunk_size=chunk_size,
        )
    except Exception:
        logger.exception("Dataset bundle processing failed for %s", dataset_name)
        gc.collect()
        raise

    results_df = batch_out["results_df"]
    invalid_df = batch_out["invalid_df"]
    warnings = list(batch_out["warnings"])
    processing_stats = batch_out.get("processing_stats", {})

    valid_rows = len(results_df)
    invalid_rows = len(invalid_df)
    total_uploaded_rows = len(raw_df)

    if valid_rows == 0:
        raise ValueError(
            "No valid customer records remained after validation. "
            "Please fix invalid fields and upload again."
        )

    if invalid_rows > 0:
        validation_status = f"Partial ({valid_rows:,} valid / {invalid_rows:,} skipped)"
        status_level = "warn"
    else:
        validation_status = f"Validated ({valid_rows:,} / {total_uploaded_rows:,} ready)"
        status_level = "ok"

    has_actual_labels, actual_label_note = check_valid_actual_target_labels(results_df)
    actual_eval = (
        evaluate_custom_dataset_against_actual(results_df) if has_actual_labels else None
    )

    if TARGET_COLUMN in results_df.columns and not has_actual_labels:
        warnings.append(f"Actual evaluation disabled: {actual_label_note}")

    key = dataset_key or compute_dataframe_signature(raw_df, dataset_name)

    return {
        "dataset_key": key,
        "dataset_name": dataset_name,
        "source_type": source_type,  # "default" or "custom"
        "file_size_bytes": file_size_bytes,
        "total_uploaded_rows": total_uploaded_rows,
        "total_columns": len(raw_df.columns),
        "valid_rows": valid_rows,
        "invalid_rows": invalid_rows,
        "results_df": results_df,
        "invalid_df": invalid_df,
        "warnings": warnings,
        "validation_status": validation_status,
        "status_level": status_level,
        "has_actual_labels": has_actual_labels,
        "actual_label_note": actual_label_note,
        "actual_eval": actual_eval,
        "low_threshold": low_threshold,
        "high_threshold": high_threshold,
        "processing_stats": processing_stats,
    }


def load_default_dataset_bundle(
    model: Any,
    metadata: Optional[Dict[str, Any]] = None,
    project_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Load data/processed/cleaned_data.csv read-only and return its scored bundle."""
    root = project_root.resolve() if project_root is not None else get_project_root()
    cleaned_path = get_cleaned_data_path(root)
    if not cleaned_path.is_file():
        raise FileNotFoundError(f"Default cleaned dataset not found at: {cleaned_path}")

    df = pd.read_csv(cleaned_path)
    return process_dataset_bundle(
        model=model,
        raw_df=df,
        dataset_name=DEFAULT_DATASET_NAME,
        source_type="default",
        metadata=metadata,
        dataset_key=compute_dataframe_signature(df, DEFAULT_DATASET_NAME),
        file_size_bytes=cleaned_path.stat().st_size,
    )


def compute_holdout_roc_curve(
    model: Any,
    metadata: Optional[Dict[str, Any]] = None,
    project_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Compute ROC curve points on the authoritative 20% stratified holdout test split."""
    root = project_root.resolve() if project_root is not None else get_project_root()
    cleaned_df = pd.read_csv(get_cleaned_data_path(root))
    _, X_test, _, y_test = prepare_train_test_split(
        cleaned_df, test_size=0.2, random_state=RANDOM_STATE
    )
    pos_idx = get_positive_class_index(model, metadata)
    y_prob = model.predict_proba(X_test)[:, pos_idx]
    fpr, tpr, _ = roc_curve(y_test.to_numpy(), y_prob)
    return {
        "fpr": fpr,
        "tpr": tpr,
        "roc_auc": float(metadata["test_metrics"]["roc_auc"])
        if metadata and "test_metrics" in metadata and "roc_auc" in metadata["test_metrics"]
        else None,
    }
