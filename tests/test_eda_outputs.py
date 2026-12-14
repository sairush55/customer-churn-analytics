"""Tests verifying Phase 3.1 EDA notebook outputs, charts, and summary report."""

import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "01_exploratory_data_analysis.ipynb"
EDA_CHARTS_DIR = PROJECT_ROOT / "screenshots" / "eda"
EDA_SUMMARY_PATH = PROJECT_ROOT / "reports" / "eda_summary.md"
MODELS_DIR = PROJECT_ROOT / "models"

EXPECTED_CHARTS = [
    "01_overall_churn_distribution.png",
    "02_churn_by_contract_type.png",
    "03_monthly_charges_by_churn.png",
    "04_tenure_by_churn.png",
    "05_churn_by_payment_method.png",
    "06_numerical_correlation_heatmap.png",
]


def test_eda_notebook_is_valid_and_executed_without_errors() -> None:
    """EDA notebook should exist, contain executed code cells, and have zero cell errors."""
    assert NOTEBOOK_PATH.is_file(), f"Missing notebook: {NOTEBOOK_PATH}"
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))

    code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
    assert len(code_cells) >= 8

    for idx, cell in enumerate(code_cells):
        assert cell.get("execution_count") is not None, f"Code cell {idx} was not executed."
        outputs = cell.get("outputs", [])
        assert len(outputs) > 0, f"Code cell {idx} produced no outputs."
        for out in outputs:
            assert out.get("output_type") != "error", f"Code cell {idx} had execution error: {out}"


def test_eda_charts_exist_and_are_valid_pngs() -> None:
    """All 6 required EDA charts should exist under screenshots/eda/ as non-empty PNGs."""
    assert EDA_CHARTS_DIR.is_dir(), f"Missing charts directory: {EDA_CHARTS_DIR}"
    png_signature = b"\x89PNG\r\n\x1a\n"

    for filename in EXPECTED_CHARTS:
        chart_path = EDA_CHARTS_DIR / filename
        assert chart_path.is_file(), f"Missing chart: {chart_path}"
        data = chart_path.read_bytes()
        assert len(data) > 10_000, f"Chart appears unexpectedly small: {chart_path}"
        assert data.startswith(png_signature), f"File is not a valid PNG: {chart_path}"


def test_eda_summary_report_contains_actual_findings_and_stratification_note() -> None:
    """EDA summary report should document actual dataset numbers and class imbalance."""
    assert EDA_SUMMARY_PATH.is_file(), f"Missing summary report: {EDA_SUMMARY_PATH}"
    report = EDA_SUMMARY_PATH.read_text(encoding="utf-8")

    # Verify verified counts/percentages and key topics appear in the report
    for expected_snippet in [
        "7,043",
        "5,174",
        "1,869",
        "73.46%",
        "26.54%",
        "stratify=y",
        "Month-to-month",
        "Electronic check",
        "0.8262",
    ]:
        assert expected_snippet in report, f"Expected '{expected_snippet}' in {EDA_SUMMARY_PATH}"


def test_eda_notebook_does_not_train_models() -> None:
    """EDA notebook should stay strictly exploratory without importing model estimators."""
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    all_source = "\n".join(
        "".join(c.get("source", []))
        for c in nb.get("cells", [])
        if c.get("cell_type") == "code"
    )
    for forbidden in ["LogisticRegression", "RandomForestClassifier", "XGBClassifier", "joblib.dump"]:
        assert forbidden not in all_source, f"Unexpected modeling code in EDA notebook: {forbidden}"
