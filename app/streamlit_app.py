"""Main Streamlit application with 2-option opening screen and clean top-bar navigation."""

import gc
import html
import logging
from pathlib import Path
import sys
from typing import Any, Dict
import pandas as pd
import streamlit as st

# Ensure repository root is importable when launched via `streamlit run app/streamlit_app.py`
_CURRENT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _CURRENT_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from app.theme import inject_noir_gold_css
from app.views.batch_prediction import render_batch_prediction
from app.views.business_dashboard import render_business_dashboard
from app.views.dataset_onboarding import render_dataset_onboarding
from app.views.model_insights import render_model_insights
from app.views.risk_segmentation import render_risk_segmentation
from app.views.single_prediction import render_single_prediction
from src.data_cleaning import get_cleaned_data_path
from src.dataset_manager import compute_holdout_roc_curve, load_default_dataset_bundle
from src.inference import (
    compute_permutation_importance_on_test,
    get_xgb_feature_importance,
    load_churn_model,
    load_model_comparison,
    load_model_metadata,
)
from src.inspect_dataset import get_project_root


logger = logging.getLogger("churn_analytics")


st.set_page_config(
    page_title="Customer Churn Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

NAV_OPTIONS = [
    "Business Dashboard",
    "Single Customer Prediction",
    "Batch Customer Prediction",
    "Customer Risk Segmentation",
    "Model Insights",
]

NAV_LABELS = {
    "Business Dashboard": "📊 Business Dashboard",
    "Single Customer Prediction": "👤 Single Customer",
    "Batch Customer Prediction": "📋 Batch Predictions",
    "Customer Risk Segmentation": "🎯 Risk Segments",
    "Model Insights": "📈 Model Insights",
}


@st.cache_resource
def get_cached_model():
    """Load the saved preprocessing + model pipeline once across user sessions."""
    return load_churn_model()


@st.cache_data
def get_cached_metadata():
    """Load saved model metadata JSON."""
    return load_model_metadata()


@st.cache_data
def get_cached_cleaned_data():
    """Load the default cleaned dataset read-only."""
    path = get_cleaned_data_path(get_project_root())
    return pd.read_csv(path)


@st.cache_data
def get_cached_model_comparison():
    """Load the saved holdout model comparison table."""
    return load_model_comparison()


@st.cache_data
def get_cached_default_bundle(_model, _metadata) -> Dict[str, Any]:
    """Build and cache scored predictions for the default dataset using the saved model."""
    return load_default_dataset_bundle(_model, metadata=_metadata)


@st.cache_data
def get_cached_holdout_roc(_model, _metadata) -> Dict[str, Any]:
    """Compute ROC curve points on the authoritative 20% holdout test split."""
    return compute_holdout_roc_curve(_model, metadata=_metadata)


@st.cache_data
def get_cached_feature_importances(_model, cleaned_df: pd.DataFrame):
    """Compute gain and test-split permutation feature importances from the saved model."""
    xgb_imp = get_xgb_feature_importance(_model, top_n=15)
    perm_imp = compute_permutation_importance_on_test(_model, cleaned_df, n_repeats=5)
    return xgb_imp, perm_imp


def _clear_downstream_filters() -> None:
    """Clear stale filter/search/pagination state whenever the active dataset changes."""
    stale_keys = [
        "batch_filter_contract",
        "batch_filter_internet",
        "batch_filter_payment",
        "batch_filter_tenure",
        "batch_filter_monthly",
        "batch_filter_risk",
        "batch_results_search",
        "batch_preview_search",
        "batch_preview_page",
        "batch_results_page",
        "risk_seg_search",
        "risk_seg_filter_tiers",
        "risk_seg_filter_contracts",
        "risk_seg_page",
        "single_customer_search",
        "single_customer_window",
        "single_selected_customer_idx",
        "_batch_full_csv_cache_key",
        "_batch_full_csv_cache_bytes",
        "_risk_all_csv_cache_key",
        "_risk_all_csv_cache_bytes",
        "last_batch_results",
    ]
    for key in stale_keys:
        st.session_state.pop(key, None)
    gc.collect()


def _activate_bundle(bundle: Dict[str, Any]) -> None:
    """Set the active centralized dataset bundle and open Business Dashboard."""
    _clear_downstream_filters()
    st.session_state["active_bundle"] = bundle
    st.session_state["last_batch_results"] = bundle["results_df"]
    st.session_state["show_onboarding"] = False
    st.session_state["_confirm_reset_pending"] = False
    st.session_state["_dataset_just_loaded"] = (
        f"Loaded **{bundle['dataset_name']}** ({bundle['valid_rows']:,} customers scored)."
    )
    st.session_state["_pending_nav_page"] = "Business Dashboard"
    st.session_state["_last_nav_page"] = "Business Dashboard"


def _activate_default_bundle(model: Any, metadata: Dict[str, Any]) -> None:
    """Restore the default cleaned dataset bundle across all five sections."""
    default_bundle = get_cached_default_bundle(model, metadata)
    _activate_bundle(default_bundle)


def _on_nav_change() -> None:
    """Sync top navigation state smoothly without leaving stale confirmation prompts."""
    st.session_state["show_onboarding"] = False
    st.session_state["_confirm_reset_pending"] = False
    st.session_state["_last_nav_page"] = st.session_state.get("nav_radio", "Business Dashboard")


def _render_top_navigation(
    model: Any,
    metadata: Dict[str, Any],
    active_bundle: Dict[str, Any],
) -> str:
    """Render the clean horizontal SaaS top bar and return the active section name."""
    is_custom = active_bundle.get("source_type") == "custom"
    dataset_label = html.escape(str(active_bundle.get("dataset_name", "Dataset")))
    rows_count = int(active_bundle.get("valid_rows", 0))

    if is_custom:
        brand_col, change_col, reset_col = st.columns([3.2, 1.05, 1.15], vertical_alignment="center")
    else:
        brand_col, change_col = st.columns([4.2, 1.2], vertical_alignment="center")
        reset_col = None

    with brand_col:
        st.markdown(
            '<div class="topbar-brand">'
            '<span class="topbar-title">📊 Customer Churn Analytics</span>'
            f'<span class="topbar-pill">{dataset_label} · {rows_count:,} customers</span>'
            "</div>",
            unsafe_allow_html=True,
        )

    with change_col:
        if st.button(
            "Change Dataset",
            key="topbar_change_btn",
            type="secondary",
            width="stretch",
            help="Return to the opening screen to switch between Default Dataset or CSV Upload",
        ):
            st.session_state["_confirm_reset_pending"] = False
            st.session_state["show_onboarding"] = True
            st.rerun()

    if reset_col is not None:
        with reset_col:
            if not st.session_state.get("_confirm_reset_pending", False):
                if st.button(
                    "Reset to Default",
                    key="topbar_reset_default_btn",
                    type="secondary",
                    width="stretch",
                    help="Switch back to the built-in 7,043 Telco customer dataset",
                ):
                    st.session_state["_confirm_reset_pending"] = True
                    st.rerun()

    if is_custom and st.session_state.get("_confirm_reset_pending", False):
        c_warn, c_yes, c_no = st.columns([3.0, 0.9, 0.8])
        with c_warn:
            st.warning("Restore the built-in 7,043 Telco customer dataset?")
        with c_yes:
            if st.button(
                "Yes, Reset",
                key="topbar_confirm_reset_btn",
                type="primary",
                width="stretch",
            ):
                _activate_default_bundle(model, metadata)
                st.rerun()
        with c_no:
            if st.button("Cancel", key="topbar_cancel_reset_btn", width="stretch"):
                st.session_state["_confirm_reset_pending"] = False
                st.rerun()

    selected_page = st.segmented_control(
        "Navigation",
        options=NAV_OPTIONS,
        selection_mode="single",
        required=True,
        default=None if "nav_radio" in st.session_state else "Business Dashboard",
        format_func=lambda opt: NAV_LABELS.get(opt, opt),
        key="nav_radio",
        on_change=_on_nav_change,
        label_visibility="collapsed",
        width="stretch",
    )
    return selected_page or "Business Dashboard"


def main() -> None:
    """Manage 2-option opening dataset chooser and clean top-nav analytics workspace."""
    inject_noir_gold_css()

    try:
        model = get_cached_model()
        metadata = get_cached_metadata()
        default_cleaned_df = get_cached_cleaned_data()
        comparison_df = get_cached_model_comparison()
    except FileNotFoundError:
        logger.exception("Required startup artifact was not found.")
        st.error(
            "Required model or dataset artifacts are unavailable. "
            "Please verify Phase 2 and Phase 3.2 scripts have been executed."
        )
        st.stop()
    except Exception:
        logger.exception("Unexpected error during application artifact initialization.")
        st.error("Unable to initialize application artifacts. Please verify project setup.")
        st.stop()

    if "active_bundle" not in st.session_state:
        st.session_state["active_bundle"] = None
    if "show_onboarding" not in st.session_state:
        st.session_state["show_onboarding"] = st.session_state["active_bundle"] is None
    if "_pending_nav_page" in st.session_state:
        st.session_state["nav_radio"] = st.session_state.pop("_pending_nav_page")

    active_bundle = st.session_state.get("active_bundle")

    # Opening Page: ONLY Default Dataset or File Upload (no sidebar or analytics chrome)
    if st.session_state.get("show_onboarding", True) or active_bundle is None:
        render_dataset_onboarding(
            model=model,
            metadata=metadata,
            default_cleaned_df=default_cleaned_df,
            active_bundle=active_bundle,
            on_activate_bundle=_activate_bundle,
            on_load_default=lambda: _activate_default_bundle(model, metadata),
            on_cancel_replace=(
                (lambda: st.session_state.__setitem__("show_onboarding", False))
                if active_bundle is not None
                else None
            ),
        )
        return

    # Workspace View: Clean Top Navigation Bar without any left sidebar
    page = _render_top_navigation(model, metadata, active_bundle)

    if page == "Business Dashboard":
        render_business_dashboard(active_bundle)
    elif page == "Single Customer Prediction":
        render_single_prediction(model, metadata, active_bundle)
    elif page == "Batch Customer Prediction":
        render_batch_prediction(model, metadata, active_bundle)
    elif page == "Customer Risk Segmentation":
        render_risk_segmentation(model, metadata, active_bundle)
    elif page == "Model Insights":
        xgb_imp_df, perm_imp_df = get_cached_feature_importances(model, default_cleaned_df)
        holdout_roc = get_cached_holdout_roc(model, metadata)
        render_model_insights(metadata, comparison_df, xgb_imp_df, perm_imp_df, holdout_roc, active_bundle)


if __name__ == "__main__":
    main()
