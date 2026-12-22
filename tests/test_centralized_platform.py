"""Tests for centralized dataset management, TreeSHAP, custom eval, and contrast CSS."""

from pathlib import Path
import io
import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
import xgboost as xgb

from app.theme import NOIR_THEME
from src.dataset_manager import (
    check_valid_actual_target_labels,
    compute_dataframe_signature,
    compute_holdout_roc_curve,
    evaluate_custom_dataset_against_actual,
    load_default_dataset_bundle,
    process_dataset_bundle,
)
from src.inference import (
    ALL_FEATURE_COLUMNS,
    DEFAULT_INFERENCE_CHUNK_SIZE,
    MAX_BATCH_ROWS,
    MAX_UPLOAD_SIZE_BYTES,
    explain_single_customer_factors,
    format_file_size,
    get_process_memory_mb,
    load_churn_model,
    load_model_metadata,
    predict_batch_customers,
    sanitize_csv_export,
    validate_uploaded_csv_file,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_default_dataset_bundle_and_signature_invalidation() -> None:
    """Default dataset bundle loads 7,043 rows cleanly and signatures detect edits."""
    model = load_churn_model()
    metadata = load_model_metadata()
    bundle = load_default_dataset_bundle(model, metadata=metadata, project_root=PROJECT_ROOT)

    assert bundle["source_type"] == "default"
    assert bundle["valid_rows"] == 7043
    assert bundle["invalid_rows"] == 0
    assert bundle["has_actual_labels"] is True
    assert bundle["actual_eval"] is not None
    assert {"Predicted_Churn", "Churn_Probability", "Risk_Category"}.issubset(
        bundle["results_df"].columns
    )

    df_small = bundle["results_df"][ALL_FEATURE_COLUMNS].head(5).copy()
    sig1 = compute_dataframe_signature(df_small, "custom.csv")
    df_modified = df_small.copy()
    df_modified.loc[0, "tenure"] = 99
    sig2 = compute_dataframe_signature(df_modified, "custom.csv")
    assert sig1 != sig2


def test_custom_dataset_evaluation_with_and_without_actual_labels() -> None:
    """Performance metrics compute only when valid actual 'Churn' labels exist."""
    model = load_churn_model()
    metadata = load_model_metadata()
    cleaned_df = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "cleaned_data.csv")

    # 1. Custom CSV WITHOUT Churn column -> actual_eval must be None
    no_label_df = cleaned_df.drop(columns=["Churn"]).head(20).copy()
    no_label_df.insert(0, "customerID", [f"NL-{i}" for i in range(len(no_label_df))])
    bundle_no_labels = process_dataset_bundle(
        model, no_label_df, "no_labels.csv", "custom", metadata=metadata
    )
    assert bundle_no_labels["has_actual_labels"] is False
    assert bundle_no_labels["actual_eval"] is None

    # 2. Custom CSV WITH invalid Churn value -> actual_eval must stay None
    bad_label_df = no_label_df.copy()
    bad_label_df["Churn"] = "Unknown"
    has_valid, _ = check_valid_actual_target_labels(bad_label_df)
    assert has_valid is False
    bundle_bad_labels = process_dataset_bundle(
        model, bad_label_df, "bad_labels.csv", "custom", metadata=metadata
    )
    assert bundle_bad_labels["has_actual_labels"] is False
    assert bundle_bad_labels["actual_eval"] is None

    # 3. Custom CSV WITH valid both-class Churn labels -> real metrics returned
    labeled_df = cleaned_df.head(30).copy()
    labeled_df["ExtraNote"] = "VIP"
    bundle_labeled = process_dataset_bundle(
        model, labeled_df, "labeled.csv", "custom", metadata=metadata
    )
    assert bundle_labeled["has_actual_labels"] is True
    assert "ExtraNote" in bundle_labeled["results_df"].columns
    ev = bundle_labeled["actual_eval"]
    assert ev is not None
    assert ev["evaluated_rows"] == 30
    assert 0.0 <= ev["recall"] <= 1.0
    assert ev["roc_auc"] is not None

    # 4. Single-class actual Churn subset -> roc_auc is None, accuracy/recall still safe
    single_class_df = bundle_labeled["results_df"][
        bundle_labeled["results_df"]["Churn"] == "No"
    ].copy()
    ev_single = evaluate_custom_dataset_against_actual(single_class_df)
    assert ev_single is not None
    assert ev_single["roc_auc"] is None


def test_local_treeshap_factors_match_xgboost_margin_and_probability() -> None:
    """TreeSHAP log-odds contributions must be mathematically consistent with predict_proba."""
    model = load_churn_model()
    cleaned_df = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "cleaned_data.csv")
    row_df = cleaned_df[ALL_FEATURE_COLUMNS].iloc[[0]]

    factors_df = explain_single_customer_factors(model, row_df, top_n=len(ALL_FEATURE_COLUMNS))
    assert len(factors_df) == len(ALL_FEATURE_COLUMNS)

    # Verify sum of grouped SHAP contributions + booster bias reproduces predict_proba
    X_tx = model.named_steps["preprocessor"].transform(row_df)
    raw_contribs = model.named_steps["classifier"].get_booster().predict(
        xgb.DMatrix(X_tx), pred_contribs=True
    )[0]
    bias = float(raw_contribs[-1])
    reconstructed_prob = float(expit(factors_df["contribution"].sum() + bias))
    model_prob = float(model.predict_proba(row_df)[0, 1])
    assert np.isclose(reconstructed_prob, model_prob, atol=1e-5)


def test_holdout_roc_curve_matches_metadata_auc() -> None:
    """Holdout ROC curve calculation should match saved metadata ROC-AUC."""
    model = load_churn_model()
    metadata = load_model_metadata()
    roc_data = compute_holdout_roc_curve(model, metadata=metadata, project_root=PROJECT_ROOT)

    assert len(roc_data["fpr"]) > 10
    assert len(roc_data["tpr"]) == len(roc_data["fpr"])
    assert np.isclose(roc_data["roc_auc"], metadata["test_metrics"]["roc_auc"], atol=1e-6)


def test_onboarding_and_global_dataset_switching_via_apptest() -> None:
    """Two-option Opening Page -> Default Dashboard -> Change Dataset -> Reset Confirmation -> Top Nav."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PROJECT_ROOT / "app" / "streamlit_app.py"), default_timeout=60)
    at.run()
    assert not at.exception

    # Opening page presents ONLY Default Dataset or File Upload without left sidebar clutter
    assert len(at.sidebar) == 0
    assert len(at.file_uploader) == 1
    default_btn = [b for b in at.button if b.label == "Use Default Dataset"][0]
    default_btn.click().run()
    assert not at.exception

    # Enters Business Dashboard showing 4 executive KPIs for 7,043 customers
    assert len(at.metric) == 4
    assert any(m.value == "7,043" for m in at.metric)

    # Inject a custom active bundle (40 rows) to verify confirmation-protected Reset & UI layout
    cleaned_df = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "cleaned_data.csv").head(40).copy()
    cleaned_df.insert(0, "customerID", [f"RST-{i:03d}" for i in range(1, 41)])
    custom_bundle = process_dataset_bundle(
        model=load_churn_model(),
        raw_df=cleaned_df,
        dataset_name="custom_40.csv",
        source_type="custom",
        metadata=load_model_metadata(),
        file_size_bytes=5200,
    )
    at.session_state["active_bundle"] = custom_bundle
    at.run()
    assert not at.exception
    assert any(m.value == "40" for m in at.metric)

    # Top-bar Batch Customer Prediction -> uses active dataset automatically with 3 KPIs + 1 download button
    [s for s in at.segmented_control if s.label == "Navigation"][0].set_value("Batch Customer Prediction").run()
    assert not at.exception
    assert len(at.metric) == 3
    assert any(m.value == "40" for m in at.metric)
    assert len(at.file_uploader) == 0

    # Change Dataset returns to the 2-option opening screen cleanly with Return button
    change_btn = [b for b in at.button if b.label == "Change Dataset"][0]
    change_btn.click().run()
    assert not at.exception
    assert len(at.file_uploader) == 1
    assert any("Return to Current Dashboard" in b.label for b in at.button)

    back_btn = [b for b in at.button if "Return to Current Dashboard" in b.label][0]
    back_btn.click().run()
    assert not at.exception

    # Reset to Default requires explicit confirmation step (Cancel / Yes, Reset)
    reset_btn = [b for b in at.button if b.label == "Reset to Default"][0]
    reset_btn.click().run()
    assert not at.exception
    cancel_btn = [b for b in at.button if b.label == "Cancel"][0]
    cancel_btn.click().run()
    assert not at.exception
    assert at.session_state["active_bundle"]["dataset_name"] == "custom_40.csv"

    # Confirmed Reset restores the built-in 7,043-customer Business Dashboard
    reset_btn2 = [b for b in at.button if b.label == "Reset to Default"][0]
    reset_btn2.click().run()
    yes_reset_btn = [b for b in at.button if b.label == "Yes, Reset"][0]
    yes_reset_btn.click().run()
    assert not at.exception
    assert at.session_state["active_bundle"]["source_type"] == "default"
    assert any(m.value == "7,043" for m in at.metric)


def test_theme_download_button_contrast_and_disabled_styles_present() -> None:
    """Centralized CSS must enforce #FFFFFF text on cobalt-blue buttons, readable disabled state, and hidden sidebar."""
    theme_text = (PROJECT_ROOT / "app" / "theme.py").read_text(encoding="utf-8")
    config_text = (PROJECT_ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    assert NOIR_THEME["bg_primary"] == "#F8FAFC"
    assert NOIR_THEME["button_text"] == "#FFFFFF"
    assert NOIR_THEME["accent_button"] == "#2563EB"
    assert NOIR_THEME["accent_button_hover"] == "#1D4ED8"
    assert NOIR_THEME["disabled_text"] == "#64748B"
    assert 'base = "light"' in config_text
    assert 'primaryColor = "#2563EB"' in config_text
    assert 'section[data-testid="stSidebar"]' in theme_text
    assert ".stDownloadButton > button" in theme_text
    assert ".stDownloadButton > button:disabled" in theme_text
    assert "0.94rem" in theme_text


def test_upload_limit_boundaries_250k_rows_and_50mb_and_streamlit_config() -> None:
    """Central limits allow <= 50 MB and 250,000 data records, and reject 250,001 or > 50 MB."""
    assert MAX_UPLOAD_SIZE_BYTES == 50 * 1024 * 1024
    assert MAX_BATCH_ROWS == 250_000

    config_text = (PROJECT_ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    assert "maxUploadSize = 50" in config_text

    # Build fast in-memory CSV streams: 1 header + N data records
    def _make_csv_stream(num_rows: int, name: str = "limit_test.csv") -> io.BytesIO:
        payload = ("a,b\n" + ("1,2\n" * num_rows)).encode("utf-8")
        buf = io.BytesIO(payload)
        buf.name = name
        return buf

    # 10 MB upload must PASS cleanly under the 50 MB limit
    buf_10mb = io.BytesIO(b"a,b\n" + b"x," + b"y" * (10 * 1024 * 1024 - 10) + b"\n")
    buf_10mb.name = "ten_mb.csv"
    df_10mb = validate_uploaded_csv_file(buf_10mb)
    assert len(df_10mb) == 1

    # Exactly 50 MB byte limit must PASS cleanly
    exact_50mb_body = b"x," + (b"y" * (50 * 1024 * 1024 - 7)) + b"\n"
    exact_50mb_bytes = b"a,b\n" + exact_50mb_body
    assert len(exact_50mb_bytes) == 50 * 1024 * 1024
    buf_50mb = io.BytesIO(exact_50mb_bytes)
    buf_50mb.name = "exact_50mb.csv"
    assert len(validate_uploaded_csv_file(buf_50mb)) == 1

    # File exceeding 50 MB (even without explicit .size attribute) must FAIL citing actual size & 50 MB limit
    oversized = io.BytesIO(b"a,b\n" + (b"x" * (50 * 1024 * 1024 + 1024)))
    oversized.name = "over_50mb.csv"
    with pytest.raises(ValueError, match=r"50\.00 MB.*50 MB"):
        validate_uploaded_csv_file(oversized)

    # Exactly 250,000 data records (250,001 lines including header) must PASS
    df_250k = validate_uploaded_csv_file(_make_csv_stream(250_000, "exact_250k.csv"))
    assert len(df_250k) == 250_000

    # 250,001 data records (< 50 MB) must FAIL citing actual count (250,001) and 250,000 limit
    with pytest.raises(ValueError, match=r"250,001 data records.*250,000"):
        validate_uploaded_csv_file(_make_csv_stream(250_001, "over_250k.csv"))

    assert "MB" in format_file_size(9_700_050)


def test_controlled_chunked_batch_inference_matches_single_pass_and_tracks_memory() -> None:
    """Controlled chunking produces identical probabilities/labels while reporting memory stats."""
    model = load_churn_model()
    metadata = load_model_metadata()
    cleaned_df = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "cleaned_data.csv").head(150).copy()

    single_chunk = predict_batch_customers(model, cleaned_df, metadata=metadata, chunk_size=500)
    multi_chunk = predict_batch_customers(model, cleaned_df, metadata=metadata, chunk_size=37)

    assert single_chunk["processing_stats"]["chunks_processed"] == 1
    assert multi_chunk["processing_stats"]["chunks_processed"] == 5
    assert multi_chunk["results_df"]["Predicted_Churn"].tolist() == single_chunk["results_df"]["Predicted_Churn"].tolist()
    assert np.allclose(
        multi_chunk["results_df"]["Churn_Probability"].to_numpy(),
        single_chunk["results_df"]["Churn_Probability"].to_numpy(),
        atol=1e-7,
    )
    mem_mb = get_process_memory_mb()
    if mem_mb is not None:
        assert mem_mb > 0


def test_custom_upload_250k_pipeline_preserves_all_rows_and_exports_full_csv() -> None:
    """250,000-row Telco CSV (< 50 MB) uploads, validates, scores via batches, and exports all 250,000 rows."""
    cleaned_df = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "cleaned_data.csv")
    tile_n = (250_000 + len(cleaned_df) - 1) // len(cleaned_df)
    df_250k = pd.concat([cleaned_df] * tile_n, ignore_index=True).iloc[:250_000].copy()
    df_250k.insert(0, "customerID", [f"SYN{i:06d}" for i in range(1, 250_001)])

    csv_bytes = df_250k.to_csv(index=False).encode("utf-8")
    assert len(csv_bytes) <= MAX_UPLOAD_SIZE_BYTES
    assert len(csv_bytes) > 10 * 1024 * 1024  # Proves > 10 MB files now succeed up to 50 MB

    buf = io.BytesIO(csv_bytes)
    buf.name = "synthetic_250k.csv"
    parsed_df = validate_uploaded_csv_file(buf)
    assert len(parsed_df) == 250_000

    model = load_churn_model()
    metadata = load_model_metadata()
    bundle = process_dataset_bundle(
        model=model,
        raw_df=parsed_df,
        dataset_name="synthetic_250k.csv",
        source_type="custom",
        metadata=metadata,
        file_size_bytes=len(csv_bytes),
        chunk_size=DEFAULT_INFERENCE_CHUNK_SIZE,
    )
    assert bundle["valid_rows"] == 250_000
    assert bundle["invalid_rows"] == 0
    assert len(bundle["results_df"]) == 250_000
    assert bundle["file_size_bytes"] == len(csv_bytes)
    assert bundle["processing_stats"]["chunks_processed"] == 10

    exported_bytes = sanitize_csv_export(bundle["results_df"]).to_csv(index=False).encode("utf-8")
    reloaded = pd.read_csv(io.BytesIO(exported_bytes))
    assert len(reloaded) == 250_000
    assert "customerID" in reloaded.columns
    assert {"Predicted_Churn", "Churn_Probability", "Risk_Category"}.issubset(reloaded.columns)


def test_all_five_views_share_active_custom_dataset_without_retraining() -> None:
    """All 5 sections consume the same injected active_bundle identically without changing the saved model."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PROJECT_ROOT / "app" / "streamlit_app.py"), default_timeout=60)
    at.run()
    assert not at.exception

    cleaned_df = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "cleaned_data.csv").head(40).copy()
    cleaned_df.insert(0, "customerID", [f"ACT-{i:03d}" for i in range(1, 41)])
    custom_bundle = process_dataset_bundle(
        model=load_churn_model(),
        raw_df=cleaned_df,
        dataset_name="shared_40.csv",
        source_type="custom",
        metadata=load_model_metadata(),
        file_size_bytes=6400,
    )
    at.session_state["active_bundle"] = custom_bundle
    at.session_state["show_onboarding"] = False
    at.run()
    assert not at.exception

    for page_name in [
        "Business Dashboard",
        "Single Customer Prediction",
        "Batch Customer Prediction",
        "Customer Risk Segmentation",
        "Model Insights",
    ]:
        [s for s in at.segmented_control if s.label == "Navigation"][0].set_value(page_name).run()
        assert not at.exception, f"Exception on shared active bundle view {page_name}: {at.exception}"
        # Confirm every view sees the 40 active customers rather than falling back to 7,043
        banner_html = " ".join(m.value for m in at.markdown)
        assert "shared_40.csv" in banner_html
        assert "40 customers" in banner_html

        expander_labels = [e.label for e in at.expander]
        if page_name == "Business Dashboard":
            assert len(at.metric) == 4
        elif page_name == "Single Customer Prediction":
            assert "Why was this customer classified this way?" in expander_labels
        elif page_name == "Batch Customer Prediction":
            assert len(at.metric) == 3
            assert "Advanced Filters" in expander_labels
        elif page_name == "Customer Risk Segmentation":
            assert len(at.metric) == 3
            assert "Risk Settings" in expander_labels
        elif page_name == "Model Insights":
            assert "Confusion Matrix & ROC Curve" in expander_labels
            assert any(m.value == "0.7914" for m in at.metric)  # Holdout test recall stays fixed
