"""Comprehensive tests for inference, CSV security, edge cases, and Streamlit pages."""

import io
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.inference import (
    ALL_FEATURE_COLUMNS,
    BATCH_OUTPUT_COLUMNS,
    assign_risk_segment,
    compute_permutation_importance_on_test,
    get_positive_class_index,
    get_xgb_feature_importance,
    load_churn_model,
    load_model_comparison,
    load_model_metadata,
    predict_batch_customers,
    predict_single_customer,
    sanitize_csv_export,
    summarize_risk_segments,
    validate_single_customer_input,
    validate_uploaded_csv_file,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _sample_customer_dict(**overrides) -> dict:
    """Return one valid customer record matching the 19 required features."""
    record = {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 3,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 92.50,
        "TotalCharges": 277.50,
    }
    record.update(overrides)
    return record


def test_model_and_metadata_load_cleanly_and_missing_paths_fail_clearly(tmp_path: Path) -> None:
    """Saved artifacts load cleanly; missing artifact paths raise clear FileNotFoundError."""
    model = load_churn_model()
    metadata = load_model_metadata()
    comparison_df = load_model_comparison()

    assert list(model.named_steps.keys()) == ["preprocessor", "classifier"]
    assert metadata["feature_columns"] == ALL_FEATURE_COLUMNS
    assert not comparison_df.empty

    with pytest.raises(FileNotFoundError):
        load_churn_model(tmp_path / "missing.joblib")
    with pytest.raises(FileNotFoundError):
        load_model_metadata(tmp_path / "missing.json")
    with pytest.raises(FileNotFoundError):
        load_model_comparison(tmp_path / "missing.csv")


def test_positive_class_index_handles_reversed_and_string_class_order() -> None:
    """Positive class probability column must be resolved from classes_, not hardcoded."""
    model = load_churn_model()
    metadata = load_model_metadata()
    assert get_positive_class_index(model, metadata) == list(model.classes_).index(1)

    class ReversedModel:
        classes_ = np.array([1, 0])

    assert get_positive_class_index(ReversedModel(), metadata) == 0

    class StringClassesModel:
        classes_ = np.array(["No", "Yes"])

    assert get_positive_class_index(StringClassesModel(), {}) == 1


def test_single_customer_prediction_and_boundary_values() -> None:
    """Single-customer inference handles boundary values and returns valid probabilities."""
    model = load_churn_model()
    metadata = load_model_metadata()

    high_risk = _sample_customer_dict(tenure=0, MonthlyCharges=0.0, TotalCharges=0.0)
    low_risk = _sample_customer_dict(
        tenure=72,
        Contract="Two year",
        PaymentMethod="Bank transfer (automatic)",
        OnlineSecurity="Yes",
        TechSupport="Yes",
        MonthlyCharges=52.0,
        TotalCharges=3744.0,
    )

    res_high = predict_single_customer(model, high_risk, metadata)
    res_low = predict_single_customer(model, low_risk, metadata)

    for res in (res_high, res_low):
        assert res["predicted_label"] in {"Yes", "No"}
        assert 0.0 <= res["churn_probability"] <= 1.0
        assert np.isclose(res["churn_probability"] + res["retained_probability"], 1.0, atol=1e-6)

    assert res_high["churn_probability"] > res_low["churn_probability"]


def test_missing_and_invalid_single_customer_inputs_raise_errors() -> None:
    """Missing keys, blanks, booleans, negative numbers, and typos must fail cleanly."""
    model = load_churn_model()
    metadata = load_model_metadata()

    incomplete = _sample_customer_dict()
    incomplete.pop("Contract")
    _, errors = validate_single_customer_input(incomplete)
    assert errors and "Contract" in errors[0]

    _, errors = validate_single_customer_input(_sample_customer_dict(PaymentMethod="   "))
    assert errors

    for bad_override in [
        {"MonthlyCharges": -10.0},
        {"TotalCharges": -1.0},
        {"tenure": -1},
        {"SeniorCitizen": 2},
        {"SeniorCitizen": True},
        {"tenure": 3.5},
        {"Contract": "Five year"},
    ]:
        with pytest.raises(ValueError):
            predict_single_customer(model, _sample_customer_dict(**bad_override), metadata)


def test_batch_prediction_preserves_extra_columns_and_handles_edge_cases() -> None:
    """Batch prediction preserves extra columns, scores 1-row/duplicate-ID CSVs, and isolates bad rows."""
    model = load_churn_model()
    metadata = load_model_metadata()

    # Empty DataFrame rejected
    with pytest.raises(ValueError, match="no rows"):
        predict_batch_customers(model, pd.DataFrame(), metadata)

    # Missing required columns rejected
    bad_cols_df = pd.DataFrame([{"gender": "Male", "tenure": 5}])
    with pytest.raises(ValueError, match="missing required column"):
        predict_batch_customers(model, bad_cols_df, metadata)

    # Duplicate stripped column headers rejected
    dup_col_df = pd.DataFrame([[1, 2]], columns=["tenure", " tenure "])
    with pytest.raises(ValueError, match="duplicate column"):
        predict_batch_customers(model, dup_col_df, metadata)

    # Single-row CSV works cleanly
    one_row_df = pd.DataFrame([{"customerID": "ONE-1", "Region": "West", **_sample_customer_dict()}])
    one_res = predict_batch_customers(model, one_row_df, metadata)
    assert len(one_res["results_df"]) == 1
    assert "Region" in one_res["results_df"].columns
    assert all(col in one_res["results_df"].columns for col in BATCH_OUTPUT_COLUMNS)

    # Mix of valid rows (with duplicate customerID, extra column, unseen category) and invalid rows
    row1 = {"customerID": "C-001", "Region": "North", **_sample_customer_dict()}
    row2 = {
        "customerID": "C-001",
        "Region": "South",
        **_sample_customer_dict(Contract="Two year", tenure=60, TotalCharges=5500.0, PaymentMethod="Crypto"),
    }
    row3_bad = {"customerID": "C-003", "Region": "East", **_sample_customer_dict(TotalCharges="not-a-number")}
    row4_bad = {"customerID": "C-004", "Region": "West", **_sample_customer_dict(tenure=-2, MonthlyCharges=None)}

    batch_df = pd.DataFrame([row1, row2, row3_bad, row4_bad])
    output = predict_batch_customers(model, batch_df, metadata)

    results_df = output["results_df"]
    invalid_df = output["invalid_df"]

    assert len(results_df) == 2
    assert len(invalid_df) == 2
    assert list(results_df["customerID"]) == ["C-001", "C-001"]
    assert list(results_df["Region"]) == ["North", "South"]
    assert list(invalid_df["customerID"]) == ["C-003", "C-004"]
    assert set(results_df["Predicted_Churn"]).issubset({"Yes", "No"})
    assert np.all((results_df["Churn_Probability"] >= 0.0) & (results_df["Churn_Probability"] <= 1.0))
    assert any("duplicate" in w.lower() for w in output["warnings"])
    assert any("unseen categorical" in w.lower() for w in output["warnings"])

    # Round-trip downloaded CSV check
    csv_bytes = sanitize_csv_export(results_df).to_csv(index=False).encode("utf-8")
    reloaded = pd.read_csv(io.BytesIO(csv_bytes))
    assert reloaded.shape == results_df.shape
    assert list(reloaded.columns) == list(results_df.columns)


def test_upload_security_validation_and_csv_formula_sanitization() -> None:
    """Uploaded CSV validator rejects unsafe/oversized/corrupt files; exporter escapes formulas."""

    class MockUpload(io.BytesIO):
        def __init__(self, data: bytes, name: str, size: int | None = None):
            super().__init__(data)
            self.name = name
            self.size = len(data) if size is None else size

    # Reject non-CSV extension
    with pytest.raises(ValueError, match="Only .csv"):
        validate_uploaded_csv_file(MockUpload(b"a,b\n1,2\n", "evil.exe"))

    # Reject empty 0-byte upload
    with pytest.raises(ValueError, match="empty"):
        validate_uploaded_csv_file(MockUpload(b"", "empty.csv"))

    # Accept 10 MB upload under the 50 MB limit
    ten_mb_df = validate_uploaded_csv_file(
        MockUpload(b"a,b\n1,2\n", "ten_mb.csv", size=10 * 1024 * 1024)
    )
    assert len(ten_mb_df) == 1

    # Reject oversized upload (> 50 MB)
    with pytest.raises(ValueError, match="upload limit"):
        validate_uploaded_csv_file(MockUpload(b"a,b\n1,2\n", "huge.csv", size=51 * 1024 * 1024))

    # Reject invalid UTF-8 bytes
    with pytest.raises(ValueError, match="valid UTF-8 CSV"):
        validate_uploaded_csv_file(MockUpload(b"\xff\xfe\x00\x00", "corrupt.csv"))

    # Sanitize CSV formula-injection payloads
    unsafe_df = pd.DataFrame(
        {
            "customerID": ["=CMD|'/C calc'!A0", "+1234", "-5678", "@SUM(A1)", "SAFE-001"],
            "Churn_Probability": [0.8, 0.2, 0.3, 0.4, 0.5],
        }
    )
    sanitized = sanitize_csv_export(unsafe_df)
    assert sanitized["customerID"].tolist() == [
        "'=CMD|'/C calc'!A0",
        "'+1234",
        "'-5678",
        "'@SUM(A1)",
        "SAFE-001",
    ]


def test_risk_segmentation_boundaries_counts_and_validation() -> None:
    """Probabilities map cleanly into Low/Medium/High segments including exact cutoffs."""
    probs = [0.0, 0.2999, 0.30, 0.5999, 0.60, 1.0]
    segments = assign_risk_segment(probs, low_threshold=0.30, high_threshold=0.60)
    assert segments == ["Low Risk", "Low Risk", "Medium Risk", "Medium Risk", "High Risk", "High Risk"]

    summary = summarize_risk_segments(segments)
    counts = dict(zip(summary["risk_segment"], summary["customer_count"]))
    assert counts == {"Low Risk": 2, "Medium Risk": 2, "High Risk": 2}

    with pytest.raises(ValueError):
        assign_risk_segment(probs, low_threshold=0.70, high_threshold=0.50)

    with pytest.raises(ValueError):
        assign_risk_segment([1.2], low_threshold=0.30, high_threshold=0.60)


def test_feature_importance_methods_return_real_non_empty_values() -> None:
    """XGBoost gain importance and test permutation importance run on saved artifacts."""
    model = load_churn_model()
    cleaned_df = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "cleaned_data.csv")

    xgb_imp = get_xgb_feature_importance(model, top_n=10)
    assert len(xgb_imp) == 10
    assert (xgb_imp["importance"] >= 0).all()
    assert xgb_imp["importance"].sum() > 0

    perm_imp = compute_permutation_importance_on_test(model, cleaned_df, n_repeats=3, random_state=42)
    assert len(perm_imp) == 19
    assert set(perm_imp["feature"]) == set(ALL_FEATURE_COLUMNS)


def test_streamlit_app_renders_all_five_pages_and_handles_empty_states() -> None:
    """Opening chooser leads cleanly to all 5 top-nav Streamlit sections and handles empty DataFrames."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PROJECT_ROOT / "app" / "streamlit_app.py"), default_timeout=60)
    at.run()
    assert not at.exception
    assert len(at.sidebar) == 0
    default_btn = [b for b in at.button if b.label == "Use Default Dataset"][0]
    default_btn.click().run()
    assert not at.exception

    pages = [
        "Business Dashboard",
        "Single Customer Prediction",
        "Batch Customer Prediction",
        "Customer Risk Segmentation",
        "Model Insights",
    ]
    for page_name in pages:
        nav_ctrl = [s for s in at.segmented_control if s.label == "Navigation"][0]
        nav_ctrl.set_value(page_name).run()
        assert not at.exception, f"Exception on page {page_name}: {at.exception}"

        if page_name == "Single Customer Prediction":
            # Verify Select from Active Dataset renders prediction metrics + TreeSHAP immediately
            assert len(at.metric) >= 4
            # Also switch to Manual Customer Entry and click Predict Churn
            mode_ctrl = [s for s in at.segmented_control if s.label == "Prediction input mode"][0]
            mode_ctrl.set_value("Manual Customer Entry").run()
            predict_btn = [b for b in at.button if b.label == "Predict Churn"][0]
            predict_btn.click().run()
            assert not at.exception
            assert len(at.metric) >= 2
            assert any("Risk Classification" == m.label for m in at.metric)
            assert any("Churn Probability" == m.label for m in at.metric)
        elif page_name == "Customer Risk Segmentation":
            at.slider[0].set_value(0.25).run()
            assert not at.exception
            assert len(at.metric) == 3

    # Verify view-level empty-data error handling does not crash
    empty_app = AppTest.from_string(
        """
import pandas as pd
from app.views.business_dashboard import render_business_dashboard
from app.views.model_insights import render_model_insights

render_business_dashboard(pd.DataFrame())
render_model_insights({}, pd.DataFrame(), pd.DataFrame(), pd.DataFrame())
"""
    )
    empty_app.run()
    assert not empty_app.exception
    assert len(empty_app.warning) >= 1
    assert len(empty_app.error) >= 1
