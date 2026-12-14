"""Inference, input validation, risk segmentation, and explainability helpers.

This module powers the Streamlit application while keeping business logic modular
and easy to unit test. It loads the saved preprocessing + model pipeline read-only
and never retrains or refits preprocessing on uploaded data.
"""

import ctypes
import gc
import json
import logging
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

# Ensure imports work cleanly regardless of entry directory
_CURRENT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _CURRENT_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.inspect_dataset import get_project_root
from src.schema import CATEGORICAL_FEATURES, ID_COLUMN, NUMERICAL_FEATURES


logger = logging.getLogger("churn_analytics")
if not logger.handlers:
    logger.addHandler(logging.NullHandler())


ALL_FEATURE_COLUMNS: List[str] = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]

# Allowed category values observed in the Telco Customer Churn schema
CATEGORICAL_OPTIONS: Dict[str, List[str]] = {
    "gender": ["Female", "Male"],
    "Partner": ["No", "Yes"],
    "Dependents": ["No", "Yes"],
    "PhoneService": ["No", "Yes"],
    "MultipleLines": ["No", "No phone service", "Yes"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["No", "No internet service", "Yes"],
    "OnlineBackup": ["No", "No internet service", "Yes"],
    "DeviceProtection": ["No", "No internet service", "Yes"],
    "TechSupport": ["No", "No internet service", "Yes"],
    "StreamingTV": ["No", "No internet service", "Yes"],
    "StreamingMovies": ["No", "No internet service", "Yes"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["No", "Yes"],
    "PaymentMethod": [
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check",
    ],
}

RISK_ORDER: List[str] = ["Low Risk", "Medium Risk", "High Risk"]
BATCH_OUTPUT_COLUMNS: Tuple[str, str, str] = (
    "Predicted_Churn",
    "Churn_Probability",
    "Risk_Category",
)

# Security and reliability safeguards for uploaded CSV files
MAX_UPLOAD_SIZE_BYTES: int = 50 * 1024 * 1024  # 50 MB
MAX_BATCH_ROWS: int = 250_000
DEFAULT_INFERENCE_CHUNK_SIZE: int = 25_000
FORMULA_INJECTION_PREFIXES: Tuple[str, ...] = ("=", "+", "-", "@", "\t", "\r")


def get_process_memory_mb() -> Optional[float]:
    """Return current process resident/working-set memory usage in MiB, or None if unavailable."""
    try:
        if sys.platform.startswith("win"):
            from ctypes import wintypes

            class _ProcessMemoryCounters(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            kernel32.K32GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(_ProcessMemoryCounters),
                wintypes.DWORD,
            ]
            kernel32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
            pmc = _ProcessMemoryCounters()
            pmc.cb = ctypes.sizeof(_ProcessMemoryCounters)
            if kernel32.K32GetProcessMemoryInfo(
                kernel32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb
            ):
                return round(pmc.WorkingSetSize / (1024 * 1024), 2)
        else:
            import resource

            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            if sys.platform == "darwin":
                return round(rss / (1024 * 1024), 2)
            return round(rss / 1024.0, 2)
    except Exception:
        return None
    return None


def get_model_path(project_root: Optional[Path] = None) -> Path:
    """Return the path to the saved fitted preprocessing + model joblib file."""
    root = project_root.resolve() if project_root is not None else get_project_root()
    return root / "models" / "best_churn_model.joblib"


def get_metadata_path(project_root: Optional[Path] = None) -> Path:
    """Return the path to the saved model metadata JSON file."""
    root = project_root.resolve() if project_root is not None else get_project_root()
    return root / "models" / "model_metadata.json"


def get_model_comparison_path(project_root: Optional[Path] = None) -> Path:
    """Return the path to the saved model comparison CSV file."""
    root = project_root.resolve() if project_root is not None else get_project_root()
    return root / "reports" / "model_comparison.csv"


def load_churn_model(model_path: Optional[Path] = None) -> Any:
    """Load the saved preprocessing + model pipeline without modifying it."""
    path = model_path.resolve() if model_path is not None else get_model_path()
    if not path.is_file():
        raise FileNotFoundError(f"Saved model pipeline not found at: {path}")
    return joblib.load(path)


def load_model_metadata(metadata_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load saved metadata describing feature order, target mapping, and metrics."""
    path = metadata_path.resolve() if metadata_path is not None else get_metadata_path()
    if not path.is_file():
        raise FileNotFoundError(f"Model metadata JSON not found at: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_model_comparison(comparison_path: Optional[Path] = None) -> pd.DataFrame:
    """Load the saved model comparison table."""
    path = comparison_path.resolve() if comparison_path is not None else get_model_comparison_path()
    if not path.is_file():
        raise FileNotFoundError(f"Model comparison CSV not found at: {path}")
    return pd.read_csv(path)


def get_positive_class_index(
    model: Any,
    metadata: Optional[Dict[str, Any]] = None,
) -> int:
    """Find the probability column index corresponding to Churn = 'Yes'."""
    if not hasattr(model, "classes_"):
        raise AttributeError("Loaded model does not expose 'classes_' attribute.")

    classes = list(model.classes_)
    pos_encoded = 1
    if metadata and "target_mapping" in metadata:
        pos_encoded = metadata["target_mapping"].get("Yes", 1)

    if pos_encoded in classes:
        return classes.index(pos_encoded)
    if "Yes" in classes:
        return classes.index("Yes")

    raise ValueError(
        f"Positive class ('Yes' / {pos_encoded}) not found in model.classes_: {classes}"
    )


def _validate_numeric_value(col: str, raw_val: Any) -> Tuple[Optional[float], Optional[str]]:
    """Validate and convert one numerical feature value, returning (value, error)."""
    if raw_val is None or isinstance(raw_val, bool):
        return None, f"{col} must be a valid number."
    if isinstance(raw_val, str) and raw_val.strip() == "":
        return None, f"{col} cannot be blank."

    try:
        num = float(raw_val)
    except (TypeError, ValueError):
        return None, f"{col} must be numeric (got {raw_val!r})."

    if not np.isfinite(num):
        return None, f"{col} cannot be NaN or infinite."
    if num < 0:
        return None, f"{col} cannot be negative (got {num})."
    if col == "SeniorCitizen" and num not in (0.0, 1.0):
        return None, f"SeniorCitizen must be 0 or 1 (got {raw_val!r})."

    if col in ("SeniorCitizen", "tenure"):
        if not float(num).is_integer():
            return None, f"{col} must be a whole integer (got {num})."
        return int(num), None

    return num, None


def validate_single_customer_input(
    record: Dict[str, Any],
    feature_columns: Sequence[str] = ALL_FEATURE_COLUMNS,
    strict_categories: bool = True,
) -> Tuple[pd.DataFrame, List[str]]:
    """Validate a single customer feature dictionary and return a 1-row DataFrame."""
    errors: List[str] = []
    cleaned: Dict[str, Any] = {}

    missing_keys = [col for col in feature_columns if col not in record]
    if missing_keys:
        errors.append(f"Missing required feature(s): {', '.join(missing_keys)}")
        return pd.DataFrame(), errors

    for col in feature_columns:
        val = record[col]
        if col in NUMERICAL_FEATURES:
            parsed, err = _validate_numeric_value(col, val)
            if err:
                errors.append(err)
            else:
                cleaned[col] = parsed
        elif col in CATEGORICAL_FEATURES:
            if val is None or (isinstance(val, float) and np.isnan(val)):
                errors.append(f"{col} is missing.")
                continue
            text = str(val).strip()
            if text == "":
                errors.append(f"{col} cannot be blank.")
                continue
            if strict_categories and col in CATEGORICAL_OPTIONS and text not in CATEGORICAL_OPTIONS[col]:
                errors.append(
                    f"Invalid value for {col}: {text!r}. Allowed: {CATEGORICAL_OPTIONS[col]}"
                )
                continue
            cleaned[col] = text

    if errors:
        return pd.DataFrame(), errors

    return pd.DataFrame([cleaned], columns=list(feature_columns)), []


def predict_single_customer(
    model: Any,
    record: Dict[str, Any],
    metadata: Optional[Dict[str, Any]] = None,
    strict_categories: bool = True,
) -> Dict[str, Any]:
    """Validate one customer record and predict churn label and probability."""
    feature_cols = metadata.get("feature_columns", ALL_FEATURE_COLUMNS) if metadata else ALL_FEATURE_COLUMNS
    input_df, errors = validate_single_customer_input(
        record,
        feature_columns=feature_cols,
        strict_categories=strict_categories,
    )
    if errors:
        raise ValueError("Invalid customer input: " + " | ".join(errors))

    pos_idx = get_positive_class_index(model, metadata)
    probs = model.predict_proba(input_df)
    preds = model.predict(input_df)

    churn_prob = float(probs[0, pos_idx])
    pred_code = int(preds[0]) if not isinstance(preds[0], str) else (1 if preds[0] == "Yes" else 0)
    pred_label = "Yes" if pred_code == 1 else "No"

    return {
        "predicted_label": pred_label,
        "predicted_code": pred_code,
        "churn_probability": churn_prob,
        "retained_probability": 1.0 - churn_prob,
    }


def get_uploaded_file_size_bytes(uploaded_file: Any) -> Optional[int]:
    """Return uploaded file byte size cleanly from .size or underlying stream buffer."""
    if uploaded_file is None:
        return None
    file_size = getattr(uploaded_file, "size", None)
    if file_size is not None:
        return int(file_size)
    if hasattr(uploaded_file, "getvalue"):
        return len(uploaded_file.getvalue())
    if hasattr(uploaded_file, "seek") and hasattr(uploaded_file, "tell"):
        pos = uploaded_file.tell()
        uploaded_file.seek(0, 2)
        end_pos = int(uploaded_file.tell())
        uploaded_file.seek(pos)
        return end_pos
    return None


def format_file_size(size_bytes: Optional[int]) -> str:
    """Format byte count into readable MB/KB plus exact byte count."""
    if size_bytes is None:
        return "Unknown"
    num_bytes = int(size_bytes)
    mb_val = num_bytes / (1024 * 1024)
    if mb_val >= 1.0:
        return f"{mb_val:.2f} MB ({num_bytes:,} bytes)"
    kb_val = num_bytes / 1024
    return f"{kb_val:.1f} KB ({num_bytes:,} bytes)"


def validate_uploaded_csv_file(
    uploaded_file: Any,
    max_bytes: int = MAX_UPLOAD_SIZE_BYTES,
    max_rows: int = MAX_BATCH_ROWS,
) -> pd.DataFrame:
    """Safely validate file extension, size, and parse an uploaded CSV file."""
    if uploaded_file is None:
        raise ValueError("No CSV file was uploaded.")

    raw_name = str(getattr(uploaded_file, "name", "uploaded.csv"))
    safe_name = Path(raw_name).name
    if not safe_name.lower().endswith(".csv"):
        raise ValueError("Only .csv files are supported for batch prediction.")

    file_size = get_uploaded_file_size_bytes(uploaded_file)
    if file_size is not None:
        if int(file_size) == 0:
            raise ValueError("Uploaded CSV file is empty (0 bytes).")
        if int(file_size) > max_bytes:
            max_mb = max_bytes / (1024 * 1024)
            raise ValueError(
                f"Uploaded file size is {format_file_size(file_size)}, which exceeds the "
                f"{max_mb:.0f} MB ({max_bytes:,} bytes) upload limit."
            )

    try:
        if hasattr(uploaded_file, "seek"):
            uploaded_file.seek(0)
        df = pd.read_csv(uploaded_file)
    except MemoryError as err:
        gc.collect()
        raise ValueError(
            "Insufficient memory while parsing this CSV file. Please close heavy tasks or upload a smaller batch."
        ) from err
    except pd.errors.EmptyDataError as err:
        raise ValueError("Uploaded CSV file contains no data or header row.") from err
    except (pd.errors.ParserError, UnicodeDecodeError) as err:
        raise ValueError(f"Uploaded file is not a valid UTF-8 CSV: {err}") from err
    except Exception as err:
        raise ValueError(f"Failed to read uploaded CSV file: {err}") from err

    if len(df) > max_rows:
        raise ValueError(
            f"Uploaded CSV contains {len(df):,} data records (excluding header), "
            f"which exceeds the {max_rows:,}-record limit."
        )

    return df


def sanitize_csv_export(df: pd.DataFrame) -> pd.DataFrame:
    """Escape spreadsheet formula prefixes (=, +, -, @) in text cells before CSV download."""
    safe_df = df.copy()
    for col in safe_df.columns:
        if pd.api.types.is_string_dtype(safe_df[col]) or safe_df[col].dtype == object:
            series = safe_df[col]
            if series.empty:
                continue
            # Vectorized prefix check handles 70K–100K exports quickly while keeping non-strings untouched
            is_str_mask = series.map(lambda v: isinstance(v, str) and len(v) > 0)
            if not is_str_mask.any():
                continue
            str_vals = series.loc[is_str_mask].astype(str)
            needs_escape = str_vals.str.startswith(FORMULA_INJECTION_PREFIXES)
            if needs_escape.any():
                target_idx = needs_escape[needs_escape].index
                safe_df.loc[target_idx, col] = "'" + safe_df.loc[target_idx, col].astype(str)
    return safe_df


def validate_and_prepare_batch_df(
    df: pd.DataFrame,
    feature_columns: Sequence[str] = ALL_FEATURE_COLUMNS,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """Validate an uploaded batch DataFrame and separate valid rows from invalid rows.

    Preserves all original input columns (including customerID and extra columns)
    while validating required features efficiently with vectorized checks.
    """
    if df is None or df.empty:
        raise ValueError("Uploaded CSV contains no rows.")

    # Normalize column whitespace while catching duplicate header collisions
    cleaned_headers = [str(col).strip() for col in df.columns]
    if len(set(cleaned_headers)) != len(cleaned_headers):
        raise ValueError("Uploaded CSV contains duplicate column names.")

    working_df = df.copy()
    working_df.columns = cleaned_headers

    missing_cols = [col for col in feature_columns if col not in working_df.columns]
    if missing_cols:
        raise ValueError(
            "Uploaded CSV is missing required column(s): " + ", ".join(missing_cols)
        )

    warnings: List[str] = []
    has_id = ID_COLUMN in working_df.columns

    # Warn if duplicate customer IDs appear in the uploaded CSV (rows are still preserved)
    if has_id:
        dup_id_count = int(working_df[ID_COLUMN].dropna().astype(str).str.strip().duplicated().sum())
        if dup_id_count > 0:
            warnings.append(
                f"Detected {dup_id_count:,} duplicate `{ID_COLUMN}` record(s) in uploaded CSV; all valid rows were scored."
            )

    # Vectorized validation across required numeric and categorical columns
    invalid_mask = pd.Series(False, index=working_df.index)
    parsed_numeric: Dict[str, pd.Series] = {}
    parsed_categorical: Dict[str, pd.Series] = {}
    unseen_categories_found: Dict[str, List[str]] = {}

    for col in feature_columns:
        series = working_df[col]
        if col in NUMERICAL_FEATURES:
            # Reject booleans explicitly because pandas coerces bools to 0/1 in to_numeric
            is_bool_cell = series.apply(lambda v: isinstance(v, bool))
            numeric_vals = pd.to_numeric(series.where(~is_bool_cell, np.nan), errors="coerce")
            bad_num = (
                is_bool_cell
                | numeric_vals.isna()
                | ~np.isfinite(numeric_vals.fillna(0.0))
                | (numeric_vals < 0)
            )
            if col == "SeniorCitizen":
                bad_num = bad_num | ~numeric_vals.isin([0.0, 1.0])
            if col in ("SeniorCitizen", "tenure"):
                bad_num = bad_num | ((numeric_vals % 1) != 0)
            invalid_mask = invalid_mask | bad_num
            parsed_numeric[col] = numeric_vals
        else:
            is_missing = series.isna()
            text_vals = series.astype(str).str.strip()
            is_blank = is_missing | (text_vals == "")
            invalid_mask = invalid_mask | is_blank
            parsed_categorical[col] = text_vals

            if col in CATEGORICAL_OPTIONS:
                valid_texts = text_vals[~is_blank]
                unseen = sorted(set(valid_texts) - set(CATEGORICAL_OPTIONS[col]))
                if unseen:
                    unseen_categories_found[col] = unseen

    if unseen_categories_found:
        details = "; ".join(f"{col}: {vals}" for col, vals in sorted(unseen_categories_found.items()))
        warnings.append(
            "Unseen categorical values detected (encoded safely via handle_unknown='ignore'): "
            + details
        )

    # Build detailed error messages ONLY for invalid rows (keeps valid-row processing fast)
    invalid_records: List[Dict[str, Any]] = []
    if invalid_mask.any():
        bad_positions = np.flatnonzero(invalid_mask.to_numpy())
        for pos in bad_positions:
            row = working_df.iloc[pos]
            row_errors: List[str] = []
            for col in feature_columns:
                raw_val = row[col]
                if col in NUMERICAL_FEATURES:
                    _, err = _validate_numeric_value(col, raw_val)
                    if err:
                        row_errors.append(err)
                elif pd.isna(raw_val) or str(raw_val).strip() == "":
                    row_errors.append(f"{col} is missing or blank.")

            bad_entry: Dict[str, Any] = {"row_number": int(pos) + 1}
            if has_id:
                bad_entry[ID_COLUMN] = row[ID_COLUMN]
            bad_entry["validation_error"] = "; ".join(row_errors)
            invalid_records.append(bad_entry)

    valid_df = working_df.loc[~invalid_mask].copy().reset_index(drop=True)
    for col, numeric_vals in parsed_numeric.items():
        valid_vals = numeric_vals.loc[~invalid_mask].reset_index(drop=True)
        valid_df[col] = valid_vals.astype(int) if col in ("SeniorCitizen", "tenure") else valid_vals.astype(float)
    for col, text_vals in parsed_categorical.items():
        valid_df[col] = text_vals.loc[~invalid_mask].reset_index(drop=True)

    invalid_df = pd.DataFrame(invalid_records)
    return valid_df, invalid_df, warnings


def assign_risk_segment(
    probabilities: Sequence[float],
    low_threshold: float = 0.30,
    high_threshold: float = 0.60,
) -> List[str]:
    """Bucket predicted churn probabilities into Low, Medium, or High Risk."""
    if not (0.0 < low_threshold < high_threshold < 1.0):
        raise ValueError(
            "Thresholds must satisfy 0 < low_threshold < high_threshold < 1 "
            f"(got low={low_threshold}, high={high_threshold})."
        )

    probs_arr = np.asarray(probabilities, dtype=np.float64)
    if probs_arr.size == 0:
        return []

    invalid_mask = ~np.isfinite(probs_arr) | (probs_arr < 0.0) | (probs_arr > 1.0)
    if np.any(invalid_mask):
        bad_idx = int(np.flatnonzero(invalid_mask)[0])
        raise ValueError(
            f"Probability must be between 0 and 1 (got {probabilities[bad_idx]})."
        )

    labels = np.select(
        [probs_arr < low_threshold, probs_arr < high_threshold],
        ["Low Risk", "Medium Risk"],
        default="High Risk",
    )
    return labels.tolist()


def summarize_risk_segments(segments: Sequence[str]) -> pd.DataFrame:
    """Count customers and calculate percentages for Low, Medium, and High Risk."""
    total = len(segments)
    counts = pd.Series(list(segments), dtype="object").value_counts()
    rows = []
    for label in RISK_ORDER:
        cnt = int(counts.get(label, 0))
        pct = (cnt / total * 100.0) if total > 0 else 0.0
        rows.append({"risk_segment": label, "customer_count": cnt, "percentage": round(pct, 2)})
    return pd.DataFrame(rows)


def predict_batch_customers(
    model: Any,
    df: pd.DataFrame,
    metadata: Optional[Dict[str, Any]] = None,
    low_threshold: float = 0.30,
    high_threshold: float = 0.60,
    chunk_size: int = DEFAULT_INFERENCE_CHUNK_SIZE,
) -> Dict[str, Any]:
    """Validate uploaded CSV data and score valid rows in controlled chunks using the saved pipeline."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")

    start_time = time.perf_counter()
    mem_before_mb = get_process_memory_mb()

    feature_cols = metadata.get("feature_columns", ALL_FEATURE_COLUMNS) if metadata else ALL_FEATURE_COLUMNS
    valid_df, invalid_df, warnings = validate_and_prepare_batch_df(df, feature_columns=feature_cols)

    if valid_df.empty:
        return {
            "results_df": pd.DataFrame(),
            "invalid_df": invalid_df,
            "warnings": warnings,
            "segment_summary": summarize_risk_segments([]),
            "processing_stats": {
                "chunk_size": int(chunk_size),
                "chunks_processed": 0,
                "elapsed_seconds": round(time.perf_counter() - start_time, 3),
                "memory_before_mb": mem_before_mb,
                "memory_after_mb": get_process_memory_mb(),
                "memory_delta_mb": 0.0,
            },
        }

    pos_idx = get_positive_class_index(model, metadata)
    X_score = valid_df[list(feature_cols)]
    total_rows = len(X_score)
    probs = np.empty(total_rows, dtype=np.float64)
    raw_preds: List[Any] = [None] * total_rows

    can_split_pipeline = (
        hasattr(model, "named_steps")
        and len(getattr(model, "steps", [])) >= 2
        and hasattr(model[:-1], "transform")
        and hasattr(model[-1], "predict_proba")
        and hasattr(model[-1], "predict")
    )

    chunks_processed = 0
    try:
        for start_idx in range(0, total_rows, chunk_size):
            end_idx = min(start_idx + chunk_size, total_rows)
            X_chunk = X_score.iloc[start_idx:end_idx]

            if can_split_pipeline:
                X_tx = model[:-1].transform(X_chunk)
                chunk_probs = model[-1].predict_proba(X_tx)[:, pos_idx]
                chunk_preds = model[-1].predict(X_tx)
                del X_tx
            else:
                chunk_probs = model.predict_proba(X_chunk)[:, pos_idx]
                chunk_preds = model.predict(X_chunk)

            probs[start_idx:end_idx] = np.asarray(chunk_probs, dtype=np.float64)
            raw_preds[start_idx:end_idx] = list(chunk_preds)
            chunks_processed += 1

            # Periodic collection keeps peak RSS bounded cleanly on multi-chunk 100K–250K runs
            if chunks_processed % 4 == 0:
                gc.collect()
    except MemoryError as err:
        gc.collect()
        raise RuntimeError(
            f"Memory exhausted while predicting chunk {chunks_processed + 1} "
            f"of {total_rows:,} records. Try closing memory-heavy programs or splitting the CSV."
        ) from err
    except Exception as err:
        raise RuntimeError(
            f"Batch prediction failed during chunk {chunks_processed + 1}: {err}"
        ) from err

    pred_labels = [
        "Yes" if (p == "Yes" or (not isinstance(p, str) and int(p) == 1)) else "No"
        for p in raw_preds
    ]
    segments = assign_risk_segment(probs, low_threshold=low_threshold, high_threshold=high_threshold)

    results_df = valid_df.copy()
    results_df["Predicted_Churn"] = pred_labels
    results_df["Churn_Probability"] = np.round(probs, 4)
    results_df["Risk_Category"] = segments

    mem_after_mb = get_process_memory_mb()
    mem_delta_mb = (
        round(mem_after_mb - mem_before_mb, 2)
        if mem_before_mb is not None and mem_after_mb is not None
        else None
    )
    elapsed_sec = round(time.perf_counter() - start_time, 3)
    logger.info(
        "Scored %d valid rows across %d chunk(s) in %.3fs (RSS=%s MB).",
        total_rows,
        chunks_processed,
        elapsed_sec,
        mem_after_mb,
    )

    return {
        "results_df": results_df,
        "invalid_df": invalid_df,
        "warnings": warnings,
        "segment_summary": summarize_risk_segments(segments),
        "processing_stats": {
            "chunk_size": int(chunk_size),
            "chunks_processed": chunks_processed,
            "elapsed_seconds": elapsed_sec,
            "memory_before_mb": mem_before_mb,
            "memory_after_mb": mem_after_mb,
            "memory_delta_mb": mem_delta_mb,
        },
    }


def _clean_transformed_feature_name(raw_name: str) -> str:
    """Turn ColumnTransformer names like 'categorical__Contract_Month-to-month' into readable labels."""
    if "__" in raw_name:
        return raw_name.split("__", 1)[1]
    return raw_name


def get_xgb_feature_importance(model: Any, top_n: int = 15) -> pd.DataFrame:
    """Extract real gain-based feature importances from the saved fitted pipeline."""
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    if not hasattr(classifier, "feature_importances_"):
        raise AttributeError("Saved classifier does not expose feature_importances_.")

    raw_names = list(preprocessor.get_feature_names_out())
    importances = np.asarray(classifier.feature_importances_, dtype=float)
    if len(raw_names) != len(importances):
        raise ValueError("Mismatch between transformed feature names and importance vector.")

    imp_df = pd.DataFrame(
        {
            "encoded_feature": raw_names,
            "feature": [_clean_transformed_feature_name(name) for name in raw_names],
            "importance": importances,
        }
    )
    total_imp = imp_df["importance"].sum()
    imp_df["importance_pct"] = (
        (imp_df["importance"] / total_imp * 100.0) if total_imp > 0 else 0.0
    )
    return imp_df.sort_values("importance", ascending=False).head(top_n).reset_index(drop=True)


def compute_permutation_importance_on_test(
    model: Any,
    cleaned_df: pd.DataFrame,
    n_repeats: int = 5,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compute test-split permutation importance (scoring='recall') over the 19 raw features.

    Uses the exact reproducible 80:20 stratified split (random_state=42) without
    refitting or modifying the saved model.
    """
    from src.train import prepare_train_test_split

    _, X_test, _, y_test = prepare_train_test_split(cleaned_df, random_state=random_state)
    perm = permutation_importance(
        model,
        X_test,
        y_test,
        scoring="recall",
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=1,
    )
    perm_df = pd.DataFrame(
        {
            "feature": list(X_test.columns),
            "recall_drop_mean": perm.importances_mean,
            "recall_drop_std": perm.importances_std,
        }
    )
    return perm_df.sort_values("recall_drop_mean", ascending=False).reset_index(drop=True)


def _map_encoded_name_to_raw_feature(
    raw_transformed_name: str,
    raw_features: Sequence[str] = ALL_FEATURE_COLUMNS,
) -> str:
    """Map a ColumnTransformer output name back to its original 19-feature name."""
    cleaned = _clean_transformed_feature_name(raw_transformed_name)
    if cleaned in raw_features:
        return cleaned
    # Match longest feature prefix first (e.g., 'Contract_Month-to-month' -> 'Contract')
    for feat in sorted(raw_features, key=len, reverse=True):
        if cleaned.startswith(f"{feat}_"):
            return feat
    return cleaned


def explain_single_customer_factors(
    model: Any,
    input_df: pd.DataFrame,
    top_n: int = 8,
) -> pd.DataFrame:
    """Compute real local TreeSHAP contributions for one customer row using XGBoost.

    Returns a DataFrame with raw feature name, customer's actual value,
    log-odds SHAP contribution (positive pushes toward Churn='Yes', negative
    pushes toward Churn='No'), and absolute impact.
    """
    if input_df is None or len(input_df) != 1:
        raise ValueError("explain_single_customer_factors expects a single-row DataFrame.")

    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]
    if not hasattr(classifier, "get_booster"):
        raise AttributeError("Local TreeSHAP explanations require an XGBoost classifier.")

    import xgboost as xgb

    feature_cols = [c for c in ALL_FEATURE_COLUMNS if c in input_df.columns]
    X_tx = preprocessor.transform(input_df[feature_cols])
    encoded_names = list(preprocessor.get_feature_names_out())

    booster = classifier.get_booster()
    # pred_contribs returns shape (1, n_encoded_features + 1) where last element is bias
    contribs = booster.predict(xgb.DMatrix(X_tx), pred_contribs=True)[0]
    feature_contribs = contribs[:-1]

    grouped_contribs: Dict[str, float] = {feat: 0.0 for feat in feature_cols}
    for enc_name, val in zip(encoded_names, feature_contribs):
        raw_feat = _map_encoded_name_to_raw_feature(enc_name, feature_cols)
        grouped_contribs[raw_feat] = grouped_contribs.get(raw_feat, 0.0) + float(val)

    rows = []
    for feat, contrib in grouped_contribs.items():
        val = input_df.iloc[0][feat]
        rows.append(
            {
                "feature": feat,
                "customer_value": str(val),
                "contribution": float(contrib),
                "abs_contribution": abs(float(contrib)),
                "direction": "Increases Churn Risk" if contrib >= 0 else "Reduces Churn Risk",
            }
        )

    out_df = pd.DataFrame(rows).sort_values("abs_contribution", ascending=False)
    return out_df.head(top_n).reset_index(drop=True)
