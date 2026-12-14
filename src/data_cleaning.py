"""Data cleaning, validation, and report generation for Telco Customer Churn.

This module reads data/raw/telco_customer_churn.csv without modifying it,
cleans TotalCharges, removes the customerID identifier, validates the result,
separates features (X) and target (y), verifies an unfitted preprocessing
pipeline, saves data/processed/cleaned_data.csv, and writes data_cleaning_report.md.
"""

from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple
import pandas as pd

# Allow running either as `python -m src.data_cleaning` or `python src/data_cleaning.py`
_CURRENT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _CURRENT_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.inspect_dataset import (
    ID_COLUMN,
    TARGET_COLUMN,
    get_project_root,
    get_raw_data_path,
    load_raw_dataset,
)
from src.schema import (
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES,
    VALID_TARGET_VALUES,
)


CLEANED_DATA_RELATIVE_PARTS = ("data", "processed", "cleaned_data.csv")
REPORT_FILENAME = "data_cleaning_report.md"


def get_cleaned_data_path(project_root: Optional[Path] = None) -> Path:
    """Build the portable path to data/processed/cleaned_data.csv."""
    root = project_root.resolve() if project_root is not None else get_project_root()
    return root.joinpath(*CLEANED_DATA_RELATIVE_PARTS)


def get_cleaning_report_path(project_root: Optional[Path] = None) -> Path:
    """Build the portable path to data_cleaning_report.md."""
    root = project_root.resolve() if project_root is not None else get_project_root()
    return root / REPORT_FILENAME


def clean_total_charges(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Convert TotalCharges to numeric and handle tenure == 0 NaN rows cleanly.

    Rows where TotalCharges becomes NaN after pd.to_numeric(..., errors="coerce")
    are checked for tenure == 0. Only rows with tenure == 0 have TotalCharges set
    to 0.0 (no median imputation is applied here).
    """
    if "TotalCharges" not in df.columns:
        raise KeyError("Expected column 'TotalCharges' was not found in the dataset.")
    if "tenure" not in df.columns:
        raise KeyError("Expected column 'tenure' was not found in the dataset.")

    # Work on a copy so the input DataFrame stays untouched
    cleaned_df = df.copy()

    original_dtype = str(cleaned_df["TotalCharges"].dtype)
    blank_string_count = int(
        cleaned_df["TotalCharges"].dropna().astype(str).str.strip().eq("").sum()
    )

    # Convert TotalCharges strings to numbers; non-numeric strings become NaN
    cleaned_df["TotalCharges"] = pd.to_numeric(cleaned_df["TotalCharges"], errors="coerce")
    converted_dtype = str(cleaned_df["TotalCharges"].dtype)

    # Find all rows where TotalCharges became NaN after conversion
    nan_mask = cleaned_df["TotalCharges"].isna()
    nan_count = int(nan_mask.sum())
    nan_indices = [int(idx) for idx in cleaned_df.index[nan_mask]]

    # Inspect tenure values on those rows
    nan_tenure_series = cleaned_df.loc[nan_mask, "tenure"]
    nan_tenure_counts = {int(k): int(v) for k, v in nan_tenure_series.value_counts(dropna=False).items()}

    zero_tenure_nan_mask = nan_mask & (cleaned_df["tenure"] == 0)
    zero_tenure_nan_count = int(zero_tenure_nan_mask.sum())
    all_nan_have_zero_tenure = (nan_count > 0) and (zero_tenure_nan_count == nan_count)

    # Record customerIDs of affected rows if customerID is present (before dropping it later)
    affected_customer_ids: List[str] = []
    if ID_COLUMN in cleaned_df.columns:
        affected_customer_ids = [str(val) for val in cleaned_df.loc[nan_mask, ID_COLUMN].tolist()]

    # Only replace TotalCharges with 0.0 when tenure == 0 is confirmed
    if zero_tenure_nan_count > 0:
        cleaned_df.loc[zero_tenure_nan_mask, "TotalCharges"] = 0.0

    remaining_nan_count = int(cleaned_df["TotalCharges"].isna().sum())

    summary = {
        "original_dtype": original_dtype,
        "converted_dtype": converted_dtype,
        "blank_string_count": blank_string_count,
        "nan_after_coercion_count": nan_count,
        "nan_row_indices": nan_indices,
        "affected_customer_ids": affected_customer_ids,
        "nan_tenure_counts": nan_tenure_counts,
        "zero_tenure_nan_count": zero_tenure_nan_count,
        "all_nan_have_zero_tenure": all_nan_have_zero_tenure,
        "replaced_with_zero_count": zero_tenure_nan_count,
        "remaining_nan_count": remaining_nan_count,
    }
    return cleaned_df, summary


def drop_identifier_column(
    df: pd.DataFrame, id_column: str = ID_COLUMN
) -> Tuple[pd.DataFrame, List[str]]:
    """Drop the identifier column so it is not used as a model feature."""
    cleaned_df = df.copy()
    dropped_columns: List[str] = []

    if id_column in cleaned_df.columns:
        cleaned_df = cleaned_df.drop(columns=[id_column])
        dropped_columns.append(id_column)

    return cleaned_df, dropped_columns


def validate_feature_columns(
    X: pd.DataFrame,
    expected_numerical: Sequence[str] = NUMERICAL_FEATURES,
    expected_categorical: Sequence[str] = CATEGORICAL_FEATURES,
) -> Dict[str, Any]:
    """Validate that numerical and categorical feature columns match expected schemas."""
    expected_num_set = set(expected_numerical)
    expected_cat_set = set(expected_categorical)
    actual_cols = set(X.columns)

    missing_num = sorted(expected_num_set - actual_cols)
    missing_cat = sorted(expected_cat_set - actual_cols)
    unexpected_cols = sorted(actual_cols - (expected_num_set | expected_cat_set))

    non_numeric_errors = [
        col
        for col in expected_numerical
        if col in X.columns and not pd.api.types.is_numeric_dtype(X[col])
    ]
    non_categorical_errors = [
        col
        for col in expected_categorical
        if col in X.columns
        and not (
            pd.api.types.is_string_dtype(X[col])
            or X[col].dtype == object
            or isinstance(X[col].dtype, pd.CategoricalDtype)
        )
    ]

    # Check for blank/whitespace-only entries in categorical columns
    blank_categorical_cells: Dict[str, int] = {}
    for col in expected_categorical:
        if col in X.columns:
            blank_count = int(X[col].dropna().astype(str).str.strip().eq("").sum())
            if blank_count > 0:
                blank_categorical_cells[col] = blank_count

    passed = not (
        missing_num
        or missing_cat
        or unexpected_cols
        or non_numeric_errors
        or non_categorical_errors
        or blank_categorical_cells
    )

    result = {
        "passed": passed,
        "numerical_columns": [col for col in expected_numerical if col in X.columns],
        "categorical_columns": [col for col in expected_categorical if col in X.columns],
        "missing_numerical": missing_num,
        "missing_categorical": missing_cat,
        "unexpected_columns": unexpected_cols,
        "non_numeric_errors": non_numeric_errors,
        "non_categorical_errors": non_categorical_errors,
        "blank_categorical_cells": blank_categorical_cells,
    }

    if not passed:
        raise ValueError(f"Feature column validation failed: {result}")

    return result


def separate_features_and_target(
    df: pd.DataFrame,
    target_column: str = TARGET_COLUMN,
    id_column: str = ID_COLUMN,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Separate input features (X) and target label (y)."""
    if target_column not in df.columns:
        raise KeyError(f"Target column '{target_column}' was not found in the dataset.")

    cols_to_drop = [target_column]
    if id_column in df.columns:
        cols_to_drop.append(id_column)

    X = df.drop(columns=cols_to_drop).copy()
    y = df[target_column].copy()
    return X, y


def validate_cleaned_dataset(
    cleaned_df: pd.DataFrame,
    original_shape: Tuple[int, int],
    dropped_columns: Sequence[str],
    target_column: str = TARGET_COLUMN,
    id_column: str = ID_COLUMN,
) -> Dict[str, Any]:
    """Run validation checks on missing values, target values, data types, and row counts."""
    # 1. Missing values check
    missing_by_col = {col: int(cnt) for col, cnt in cleaned_df.isna().sum().items()}
    total_missing = sum(missing_by_col.values())
    missing_passed = total_missing == 0

    # 2. Target values check
    has_target = target_column in cleaned_df.columns
    if has_target:
        target_nulls = int(cleaned_df[target_column].isna().sum())
        unique_targets = set(cleaned_df[target_column].dropna().unique().tolist())
        target_counts = {
            str(k): int(v) for k, v in cleaned_df[target_column].value_counts(dropna=False).items()
        }
        target_passed = (
            target_nulls == 0
            and len(unique_targets) > 0
            and unique_targets.issubset(VALID_TARGET_VALUES)
        )
    else:
        target_nulls = -1
        unique_targets = set()
        target_counts = {}
        target_passed = False

    # 3. Data types & identifier removal check
    X_preview, _ = separate_features_and_target(cleaned_df, target_column=target_column, id_column=id_column)
    feature_validation = validate_feature_columns(X_preview)
    id_removed = id_column not in cleaned_df.columns
    dtypes_passed = (
        feature_validation["passed"]
        and id_removed
        and pd.api.types.is_numeric_dtype(cleaned_df["TotalCharges"])
    )

    # 4. Row and column count check
    expected_rows = original_shape[0]
    expected_cols = original_shape[1] - len(dropped_columns)
    actual_rows, actual_cols = cleaned_df.shape
    row_count_passed = actual_rows == expected_rows
    col_count_passed = actual_cols == expected_cols

    all_passed = missing_passed and target_passed and dtypes_passed and row_count_passed and col_count_passed

    validation_results = {
        "all_passed": all_passed,
        "missing_values": {
            "passed": missing_passed,
            "total_missing": total_missing,
        },
        "target_values": {
            "passed": target_passed,
            "column": target_column,
            "null_count": target_nulls,
            "unique_values": sorted(str(v) for v in unique_targets),
            "distribution": target_counts,
        },
        "data_types": {
            "passed": dtypes_passed,
            "id_column_removed": id_removed,
            "total_charges_dtype": str(cleaned_df["TotalCharges"].dtype),
            "numerical_feature_count": len(feature_validation["numerical_columns"]),
            "categorical_feature_count": len(feature_validation["categorical_columns"]),
            "dtypes": {col: str(dtype) for col, dtype in cleaned_df.dtypes.items()},
        },
        "row_counts": {
            "passed": row_count_passed and col_count_passed,
            "original_shape": original_shape,
            "final_shape": (actual_rows, actual_cols),
            "expected_rows": expected_rows,
            "actual_rows": actual_rows,
            "expected_cols": expected_cols,
            "actual_cols": actual_cols,
        },
    }

    if not all_passed:
        raise ValueError(f"Cleaned dataset validation failed: {validation_results}")

    return validation_results


def save_cleaned_dataset(df: pd.DataFrame, output_path: Path) -> Path:
    """Save the cleaned dataset to CSV without row index."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return output_path


def build_cleaning_report(summary: Dict[str, Any]) -> str:
    """Generate a clear Markdown report documenting Phase 2 cleaning and validation."""
    tc = summary["total_charges_cleaning"]
    val = summary["validation"]
    orig_rows, orig_cols = summary["original_shape"]
    final_rows, final_cols = summary["final_shape"]
    x_rows, x_cols = summary["x_shape"]
    y_rows = summary["y_shape"][0]

    lines = [
        "# Telco Customer Churn - Data Cleaning & Preprocessing Report",
        "",
        f"- **Raw source file (unmodified):** `{summary['raw_data_display']}`",
        f"- **Cleaned output file:** `{summary['cleaned_data_display']}`",
        "- **Note:** No machine learning model was trained, and preprocessing transformers were kept unfitted to prevent data leakage.",
        "",
        "## 1. Original Dataset Shape",
        f"- **Rows:** {orig_rows:,}",
        f"- **Columns:** {orig_cols}",
        "",
        "## 2. Missing-Value Handling (`TotalCharges`)",
        f"- **Whitespace-only strings before conversion:** {tc['blank_string_count']}",
        f"- **Method used:** `pd.to_numeric(df['TotalCharges'], errors='coerce')`",
        f"- **Rows where `TotalCharges` became `NaN`:** {tc['nan_after_coercion_count']}",
        f"- **`tenure` distribution on those `NaN` rows:** `{tc['nan_tenure_counts']}`",
        f"- **Confirmed all `NaN` rows have `tenure == 0`:** `{tc['all_nan_have_zero_tenure']}` ({tc['zero_tenure_nan_count']} of {tc['nan_after_coercion_count']} rows)",
        f"- **Affected row indices:** `{tc['nan_row_indices']}`",
        f"- **Affected `customerID` values:** `{', '.join(tc['affected_customer_ids'])}`",
        f"- **Action taken:** Replaced `TotalCharges` with `0.0` for all {tc['replaced_with_zero_count']} `tenure == 0` rows (median imputation was NOT used for these rows).",
        f"- **Remaining `NaN` values in `TotalCharges`:** {tc['remaining_nan_count']}",
        "",
        "## 3. Data Type Conversions",
        "| Column | Original Type | Converted Type | Conversion Method |",
        "|---|---|---|---|",
        f"| `TotalCharges` | `{tc['original_dtype']}` | `{tc['converted_dtype']}` | `pd.to_numeric(..., errors=\"coerce\")` + `0.0` for `tenure == 0` |",
        "",
        "## 4. Dropped Columns",
        "| Column | Reason |",
        "|---|---|",
    ]

    if summary["dropped_columns"]:
        for col in summary["dropped_columns"]:
            lines.append(f"| `{col}` | Unique customer identifier; excluded from model features |")
    else:
        lines.append("| None | No columns dropped |")

    lines.extend(
        [
            "",
            "## 5. Final Dataset & Feature Split Shapes",
            f"- **Cleaned dataset (`cleaned_data.csv`) shape:** {final_rows:,} rows x {final_cols} columns",
            f"- **Features (`X`) shape:** {x_rows:,} rows x {x_cols} columns",
            f"- **Target (`y`, `{TARGET_COLUMN}`) shape:** ({y_rows:,},)",
            f"- **Numerical features ({len(summary['numerical_features'])}):** `{', '.join(summary['numerical_features'])}`",
            f"- **Categorical features ({len(summary['categorical_features'])}):** `{', '.join(summary['categorical_features'])}`",
            "",
            "## 6. Reusable Preprocessing Pipeline (Unfitted)",
            "- **Transformer type:** `sklearn.compose.ColumnTransformer`",
            "- **Numerical pipeline:** `SimpleImputer(strategy=\"median\")` -> `StandardScaler()`",
            "- **Categorical pipeline:** `SimpleImputer(strategy=\"most_frequent\")` -> `OneHotEncoder(handle_unknown=\"ignore\")`",
            f"- **Pipeline built in current environment?** `{summary['pipeline_built']}`",
            f"- **Fitted on full dataset?** `{summary['pipeline_fitted']}` (must remain `False` until training split)",
        ]
    )
    if summary["pipeline_error"]:
        lines.append(f"- **Environment error when importing scikit-learn:** `{summary['pipeline_error']}`")

    leakage_status = (
        "PASS"
        if (summary["pipeline_built"] and summary["pipeline_fitted"] is False)
        else "BLOCKED"
    )
    leakage_details = (
        f"Preprocessing `ColumnTransformer` unfitted: `{not summary['pipeline_fitted']}`"
        if summary["pipeline_built"]
        else f"Could not verify runtime `ColumnTransformer` because scikit-learn failed to load: `{summary['pipeline_error']}`"
    )

    lines.extend(
        [
            "",
            "## 7. Validation Results",
            "| Check | Status | Details |",
            "|---|---|---|",
            f"| Missing values | {'PASS' if val['missing_values']['passed'] else 'FAIL'} | Total missing values in cleaned dataset: {val['missing_values']['total_missing']} |",
            f"| Target values (`{TARGET_COLUMN}`) | {'PASS' if val['target_values']['passed'] else 'FAIL'} | Nulls: {val['target_values']['null_count']}; Values: {val['target_values']['unique_values']}; Counts: {val['target_values']['distribution']} |",
            f"| Data types & schema | {'PASS' if val['data_types']['passed'] else 'FAIL'} | `TotalCharges` dtype: `{val['data_types']['total_charges_dtype']}`; `{ID_COLUMN}` removed: `{val['data_types']['id_column_removed']}`; 4 numerical + 15 categorical features valid |",
            f"| Row & column counts | {'PASS' if val['row_counts']['passed'] else 'FAIL'} | Original `{orig_rows:,} x {orig_cols}` -> Final `{final_rows:,} x {final_cols}` |",
            f"| Leakage prevention | {leakage_status} | {leakage_details} |",
            "",
        ]
    )

    return "\n".join(lines)


def _format_relative_display(path: Path, project_root: Path) -> str:
    """Format a path relative to project_root with forward slashes when possible."""
    try:
        return path.resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def run_cleaning_pipeline(
    raw_path: Optional[Path] = None,
    cleaned_path: Optional[Path] = None,
    report_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Execute the full Phase 2 data cleaning and validation workflow."""
    project_root = get_project_root()
    source_path = raw_path if raw_path is not None else get_raw_data_path(project_root)
    output_path = cleaned_path if cleaned_path is not None else get_cleaned_data_path(project_root)
    md_report_path = report_path if report_path is not None else get_cleaning_report_path(project_root)

    # 1. Read the original raw CSV without modifying it
    raw_df = load_raw_dataset(source_path)
    original_shape = raw_df.shape

    # 2-5. Convert TotalCharges to numeric, verify tenure == 0 on NaN rows, and replace with 0.0
    tc_cleaned_df, tc_summary = clean_total_charges(raw_df)

    # 6. Drop customerID from cleaned data / model features
    cleaned_df, dropped_columns = drop_identifier_column(tc_cleaned_df, id_column=ID_COLUMN)

    # 7 & 12. Validate missing values, target values, data types, and row/column counts
    validation_results = validate_cleaned_dataset(
        cleaned_df=cleaned_df,
        original_shape=original_shape,
        dropped_columns=dropped_columns,
        target_column=TARGET_COLUMN,
        id_column=ID_COLUMN,
    )

    # 8. Separate features (X) and target (y)
    X, y = separate_features_and_target(cleaned_df, target_column=TARGET_COLUMN, id_column=ID_COLUMN)
    feature_validation = validate_feature_columns(X)

    # 9-10. Build reusable preprocessing pipeline and verify it is NOT fitted
    preprocessor = None
    pipeline_built = False
    pipeline_fitted: Optional[bool] = None
    pipeline_error: Optional[str] = None
    try:
        from src.preprocessing import build_preprocessing_pipeline, is_pipeline_fitted

        preprocessor = build_preprocessing_pipeline(
            numerical_features=feature_validation["numerical_columns"],
            categorical_features=feature_validation["categorical_columns"],
        )
        pipeline_built = True
        pipeline_fitted = is_pipeline_fitted(preprocessor)
        if pipeline_fitted:
            raise RuntimeError(
                "Preprocessing pipeline must remain unfitted in Phase 2 to prevent data leakage."
            )
    except ImportError as err:
        pipeline_error = str(err)

    # 11. Save cleaned copy to data/processed/cleaned_data.csv
    save_cleaned_dataset(cleaned_df, output_path)

    summary: Dict[str, Any] = {
        "raw_data_display": _format_relative_display(source_path, project_root),
        "cleaned_data_display": _format_relative_display(output_path, project_root),
        "original_shape": original_shape,
        "final_shape": cleaned_df.shape,
        "x_shape": X.shape,
        "y_shape": y.shape,
        "dropped_columns": dropped_columns,
        "numerical_features": feature_validation["numerical_columns"],
        "categorical_features": feature_validation["categorical_columns"],
        "total_charges_cleaning": tc_summary,
        "validation": validation_results,
        "pipeline_built": pipeline_built,
        "pipeline_fitted": pipeline_fitted,
        "pipeline_error": pipeline_error,
        "preprocessor": preprocessor,
        "cleaned_df": cleaned_df,
        "X": X,
        "y": y,
    }

    # 14. Generate and save data_cleaning_report.md
    report_text = build_cleaning_report(summary)
    md_report_path.parent.mkdir(parents=True, exist_ok=True)
    md_report_path.write_text(report_text, encoding="utf-8")
    summary["report_text"] = report_text
    summary["report_path"] = md_report_path

    return summary


def main() -> int:
    """CLI entrypoint for Phase 2 data cleaning and report generation."""
    raw_path = get_raw_data_path()
    print(f"Reading raw dataset from: {raw_path}")

    try:
        summary = run_cleaning_pipeline(raw_path=raw_path)
    except (FileNotFoundError, IsADirectoryError, KeyError, ValueError) as err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 1
    except Exception as err:
        print(f"ERROR: Unexpected failure during data cleaning: {err}", file=sys.stderr)
        return 1

    print("\n" + summary["report_text"])
    print(f"\nCleaned dataset saved to: {get_cleaned_data_path()}")
    print(f"Cleaning report saved to: {summary['report_path']}")

    if summary["pipeline_error"]:
        print(
            f"\nERROR: scikit-learn preprocessing pipeline could not be verified: {summary['pipeline_error']}",
            file=sys.stderr,
        )
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
