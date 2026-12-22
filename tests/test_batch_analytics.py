"""Tests for the Noir + Gold Batch Analytics filtering, pagination, summary, and UI."""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from app.theme import style_prediction_results_table
from src.batch_analytics import (
    build_prediction_display_table,
    compute_batch_summary_metrics,
    filter_batch_results,
    filter_dataframe_by_search,
    paginate_dataframe,
)
from src.inference import load_churn_model, load_model_metadata, predict_batch_customers


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _make_scored_batch_df() -> pd.DataFrame:
    """Create a realistic scored batch DataFrame via the saved pipeline."""
    model = load_churn_model()
    metadata = load_model_metadata()
    cleaned_df = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "cleaned_data.csv")
    sample_input = cleaned_df.drop(columns=["Churn"]).head(30).copy()
    sample_input.insert(
        0, "customerID", [f"CUST-{i:04d}" for i in range(1, len(sample_input) + 1)]
    )
    out = predict_batch_customers(model, sample_input, metadata)
    return out["results_df"]


def test_batch_filters_and_search_work_accurately() -> None:
    """All 6 business/risk filters and case-insensitive search should narrow rows accurately."""
    scored_df = _make_scored_batch_df()
    assert len(scored_df) == 30

    # Filter by Contract, InternetService, PaymentMethod, Risk_Category, Tenure, MonthlyCharges
    filtered = filter_batch_results(
        scored_df,
        contracts=["Month-to-month"],
        internet_services=["Fiber optic"],
        payment_methods=["Electronic check"],
        tenure_range=(0, 36),
        monthly_charges_range=(50.0, 120.0),
        risk_categories=["High Risk", "Medium Risk"],
    )
    assert (filtered["Contract"] == "Month-to-month").all()
    assert (filtered["InternetService"] == "Fiber optic").all()
    assert (filtered["PaymentMethod"] == "Electronic check").all()
    assert (filtered["tenure"] <= 36).all()
    assert ((filtered["MonthlyCharges"] >= 50.0) & (filtered["MonthlyCharges"] <= 120.0)).all()
    assert set(filtered["Risk_Category"]).issubset({"High Risk", "Medium Risk"})

    # Search by customerID substring
    searched = filter_dataframe_by_search(scored_df, "cust-0005")
    assert list(searched["customerID"]) == ["CUST-0005"]


def test_pagination_slices_and_handles_edge_cases() -> None:
    """Pagination should slice cleanly, clamp out-of-range pages, and handle empty frames."""
    scored_df = _make_scored_batch_df()

    page1, info1 = paginate_dataframe(scored_df, page=1, page_size=10)
    assert len(page1) == 10
    assert info1 == {"page": 1, "total_pages": 3, "total_rows": 30, "start_row": 1, "end_row": 10}

    page99, info99 = paginate_dataframe(scored_df, page=99, page_size=10)
    assert len(page99) == 10
    assert info99["page"] == 3
    assert info99["start_row"] == 21
    assert info99["end_row"] == 30

    empty_slice, empty_info = paginate_dataframe(scored_df.iloc[:0], page=1, page_size=10)
    assert empty_slice.empty
    assert empty_info == {"page": 1, "total_pages": 1, "total_rows": 0, "start_row": 0, "end_row": 0}

    with pytest.raises(ValueError):
        paginate_dataframe(scored_df, page=1, page_size=0)


def test_batch_summary_and_display_table_formatting() -> None:
    """Summary KPIs and prediction results table columns should match actual model outputs."""
    scored_df = _make_scored_batch_df()
    summary = compute_batch_summary_metrics(scored_df)

    assert summary["total_customers"] == 30
    assert summary["predicted_churn"] + summary["predicted_retained"] == 30
    assert np.isclose(summary["avg_churn_probability"], scored_df["Churn_Probability"].mean())
    assert summary["high_risk_customers"] == int((scored_df["Risk_Category"] == "High Risk").sum())

    empty_summary = compute_batch_summary_metrics(scored_df.iloc[:0])
    assert empty_summary["total_customers"] == 0
    assert empty_summary["avg_churn_probability"] == 0.0

    display_df = build_prediction_display_table(scored_df)
    assert list(display_df.columns) == [
        "customerID",
        "Contract",
        "tenure",
        "MonthlyCharges",
        "Predicted_Churn",
        "Churn_Probability",
        "Risk_Category",
    ]
    styler = style_prediction_results_table(display_df)
    assert "High Risk" in styler.to_html() or "Low Risk" in styler.to_html()


def test_batch_analytics_streamlit_view_handles_single_and_multi_row_batches() -> None:
    """Redesigned Batch Analytics view should render cleanly via AppTest on 1-row and multi-row data."""
    from streamlit.testing.v1 import AppTest

    # Verify default opening -> top-bar Batch navigation
    at = AppTest.from_file(str(PROJECT_ROOT / "app" / "streamlit_app.py"), default_timeout=60)
    at.run()
    [b for b in at.button if b.label == "Use Default Dataset"][0].click().run()
    [s for s in at.segmented_control if s.label == "Navigation"][0].set_value("Batch Customer Prediction").run()
    assert not at.exception

    # Verify view handles a 1-row scored bundle (min_tenure == max_tenure edge case)
    single_row_script = """
import pandas as pd
from app.views.batch_prediction import render_batch_prediction
from src.dataset_manager import process_dataset_bundle
from src.inference import load_churn_model, load_model_metadata

model = load_churn_model()
metadata = load_model_metadata()
cleaned_df = pd.read_csv("data/processed/cleaned_data.csv")
one_row = cleaned_df.drop(columns=["Churn"]).head(1).copy()
one_row.insert(0, "customerID", ["ONE-001"])
bundle = process_dataset_bundle(model, one_row, "one_row.csv", "custom", metadata=metadata)
render_batch_prediction(model, metadata, bundle)
"""
    at_single = AppTest.from_string(single_row_script, default_timeout=60)
    at_single.run()
    assert not at_single.exception
    assert len(at_single.metric) == 3
    assert len(at_single.file_uploader) == 0
