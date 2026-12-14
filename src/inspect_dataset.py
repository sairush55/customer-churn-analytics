"""Read-only inspection script for the raw Telco Customer Churn dataset.

This script loads data/raw/telco_customer_churn.csv without modifying it,
inspects its structure and contents, prints a clear inspection report,
and saves the report as a Markdown file.
"""

from pathlib import Path
import sys
from typing import Optional
import pandas as pd


# Define key dataset column roles
ID_COLUMN = "customerID"
TARGET_COLUMN = "Churn"
DATASET_RELATIVE_PARTS = ("data", "raw", "telco_customer_churn.csv")


def get_project_root() -> Path:
    """Resolve the project root directory relative to this script's location."""
    return Path(__file__).resolve().parent.parent


def get_raw_data_path(project_root: Optional[Path] = None) -> Path:
    """Build the portable path to data/raw/telco_customer_churn.csv."""
    root = project_root.resolve() if project_root is not None else get_project_root()
    return root.joinpath(*DATASET_RELATIVE_PARTS)


# Default module-level paths resolved relative to this script
PROJECT_ROOT = get_project_root()
RAW_DATA_PATH = get_raw_data_path(PROJECT_ROOT)
REPORT_PATH = PROJECT_ROOT / "dataset_inspection_report.md"


def validate_dataset_path(csv_path: Path) -> Path:
    """Verify the dataset path exists and points to a file before loading."""
    expected_path = csv_path.resolve()

    if not expected_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found at: {expected_path}\n"
            "Expected file at data/raw/telco_customer_churn.csv relative to the project root.\n"
            "Please place telco_customer_churn.csv at that path and run this script again."
        )

    if expected_path.is_dir():
        # List any CSV filenames found inside the directory only to guide the user; never substitute them.
        nested_csvs = sorted(p.name for p in expected_path.iterdir() if p.is_file() and p.suffix.lower() == ".csv")
        hint = (
            f" Found CSV file(s) inside that folder ({', '.join(nested_csvs)}); "
            "place the CSV file directly at data/raw/telco_customer_churn.csv instead."
            if nested_csvs
            else ""
        )
        raise IsADirectoryError(
            f"Expected a CSV file at: {expected_path}, but found a directory instead.{hint}"
        )

    if not expected_path.is_file():
        raise FileNotFoundError(
            f"Expected a regular CSV file at: {expected_path}, but the path is not a file."
        )

    return expected_path


def load_raw_dataset(csv_path: Optional[Path] = None) -> pd.DataFrame:
    """Load the raw CSV file without changing any values."""
    target_path = csv_path if csv_path is not None else get_raw_data_path()
    validated_path = validate_dataset_path(target_path)

    # Read the CSV file as-is without altering or cleaning any records
    return pd.read_csv(validated_path)


def get_column_role(column_name: str) -> str:
    """Return whether a column is the identifier, target, or a feature."""
    if column_name == ID_COLUMN:
        return "Identifier"
    if column_name == TARGET_COLUMN:
        return "Target"
    return "Feature"


def build_inspection_report(df: pd.DataFrame, csv_path: Path) -> str:
    """Build a readable Markdown report from the raw dataset inspection."""
    lines = []

    # 1. Header and file information
    lines.append("# Telco Customer Churn - Dataset Inspection Report")
    lines.append("")
    try:
        source_display = csv_path.resolve().relative_to(get_project_root()).as_posix()
    except ValueError:
        source_display = str(csv_path.resolve())
    lines.append(f"- **Source file:** `{source_display}`")
    lines.append(f"- **Identifier column:** `{ID_COLUMN}`")
    lines.append(f"- **Target column:** `{TARGET_COLUMN}`")
    lines.append("- **Note:** This inspection is strictly read-only. No data was cleaned or modified.")
    lines.append("")

    # 2. Dataset shape
    rows, cols = df.shape
    lines.append("## 1. Dataset Shape")
    lines.append(f"- **Rows:** {rows:,}")
    lines.append(f"- **Columns:** {cols}")
    lines.append("")

    # 3. Column names, roles, and data types
    lines.append("## 2. Column Names, Roles, and Data Types")
    lines.append("| # | Column Name | Role | Data Type |")
    lines.append("|---:|---|---|---|")
    for idx, col in enumerate(df.columns, start=1):
        role = get_column_role(col)
        dtype = str(df[col].dtype)
        lines.append(f"| {idx} | `{col}` | {role} | `{dtype}` |")
    lines.append("")

    # 4. Missing values (both standard NaN/null and blank/whitespace-only text cells)
    lines.append("## 3. Missing Values")
    null_counts = df.isna().sum()
    lines.append("| Column Name | Null (`NaN`) Count | Null (%) | Blank/Whitespace Strings |")
    lines.append("|---|---:|---:|---:|")
    for col in df.columns:
        null_count = int(null_counts[col])
        null_pct = (null_count / rows * 100) if rows > 0 else 0.0

        # Check for empty or space-only strings in text columns without changing the data
        if pd.api.types.is_string_dtype(df[col]) or df[col].dtype == object:
            blank_count = int(df[col].dropna().astype(str).str.strip().eq("").sum())
        else:
            blank_count = 0

        lines.append(f"| `{col}` | {null_count} | {null_pct:.2f}% | {blank_count} |")
    lines.append("")

    # 5. Duplicate records
    lines.append("## 4. Duplicate Records")
    full_row_duplicates = int(df.duplicated().sum())
    lines.append(f"- **Exact duplicate rows:** {full_row_duplicates}")
    if ID_COLUMN in df.columns:
        id_duplicates = int(df[ID_COLUMN].duplicated().sum())
        unique_ids = int(df[ID_COLUMN].nunique(dropna=False))
        lines.append(f"- **Duplicate `{ID_COLUMN}` values:** {id_duplicates}")
        lines.append(f"- **Unique `{ID_COLUMN}` values:** {unique_ids:,}")
    else:
        lines.append(f"- **Warning:** Identifier column `{ID_COLUMN}` was not found in the dataset.")
    lines.append("")

    # 6. Unique values in categorical columns
    lines.append("## 5. Categorical Columns & Unique Values")
    categorical_cols = [
        col for col in df.columns
        if pd.api.types.is_string_dtype(df[col])
        or df[col].dtype == object
        or isinstance(df[col].dtype, pd.CategoricalDtype)
        or df[col].dtype == bool
    ]

    if not categorical_cols:
        lines.append("No categorical columns found.")
    else:
        for col in categorical_cols:
            unique_count = int(df[col].nunique(dropna=False))
            # Avoid printing thousands of raw customer IDs
            if col == ID_COLUMN:
                lines.append(f"- **`{col}` (Identifier):** {unique_count:,} unique values (individual IDs omitted)")
                continue

            # Show unique values and their counts for each categorical column
            value_counts = df[col].value_counts(dropna=False)
            if unique_count <= 20:
                formatted_values = ", ".join(f"`{val}` ({cnt})" for val, cnt in value_counts.items())
                lines.append(f"- **`{col}`** ({unique_count} unique): {formatted_values}")
            else:
                # If a text column has many unique values (for example, unparsed numbers), show a short preview
                sample_vals = ", ".join(f"`{val}`" for val in value_counts.index[:10])
                lines.append(
                    f"- **`{col}`** ({unique_count:,} unique - showing top 10): {sample_vals}"
                )
    lines.append("")

    # 7. Target column distribution
    lines.append(f"## 6. Target Column Distribution (`{TARGET_COLUMN}`)")
    if TARGET_COLUMN in df.columns:
        target_counts = df[TARGET_COLUMN].value_counts(dropna=False)
        target_pcts = df[TARGET_COLUMN].value_counts(dropna=False, normalize=True) * 100
        lines.append(f"| `{TARGET_COLUMN}` Value | Count | Percentage |")
        lines.append("|---|---:|---:|")
        for val, count in target_counts.items():
            pct = target_pcts[val]
            lines.append(f"| `{val}` | {int(count):,} | {pct:.2f}% |")
    else:
        lines.append(f"**Warning:** Target column `{TARGET_COLUMN}` was not found in the dataset.")
    lines.append("")

    # 8. Numerical column summary statistics
    lines.append("## 7. Numerical Column Summary Statistics")
    numeric_df = df.select_dtypes(include="number")
    if numeric_df.empty:
        lines.append("No numerical columns found.")
    else:
        # Format summary statistics into a clean text table
        stats_text = numeric_df.describe().T.round(4).to_string()
        lines.append("```text")
        lines.append(stats_text)
        lines.append("```")
    lines.append("")

    return "\n".join(lines)


def main() -> int:
    """Run the dataset inspection workflow and report any errors."""
    raw_data_path = get_raw_data_path()
    report_path = get_project_root() / "dataset_inspection_report.md"

    print(f"Looking for raw dataset at: {raw_data_path}")

    try:
        # Load the raw dataset without changing it
        df = load_raw_dataset(raw_data_path)
    except (FileNotFoundError, IsADirectoryError) as err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 1
    except Exception as err:
        print(f"ERROR: Failed to read dataset: {err}", file=sys.stderr)
        return 1

    # Generate the inspection report
    report = build_inspection_report(df, raw_data_path)

    # Print the report to the terminal
    print("\n" + report)

    # Save the report to disk for easy review
    report_path.write_text(report, encoding="utf-8")
    print(f"\nInspection report saved to: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
