"""Main Streamlit application with centralized dataset state and navigation."""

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
    initial_sidebar_state="expanded",
)

NAV_OPTIONS = [
    "Business Dashboard",
    "Single Customer Prediction",
    "Batch Customer Prediction",
    "Customer Risk Segmentation",
    "Model Insights",
]

NAV_LABELS = {
    "Business Dashboard": "📊  Business Dashboard",
    "Single Customer Prediction": "👤  Single Customer Prediction",
    "Batch Customer Prediction": "📋  Batch Customer Prediction",
    "Customer Risk Segmentation": "🎯  Customer Risk Segmentation",
    "Model Insights": "📈  Model Insights",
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
    """Exit dataset onboarding immediately when the user selects a workspace section."""
    st.session_state["show_onboarding"] = False
    st.session_state["_confirm_reset_pending"] = False
    st.session_state["_last_nav_page"] = st.session_state.get("nav_radio", "Business Dashboard")


def main() -> None:
    """Configure sidebar navigation, compact dataset controls, and active workspace views."""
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

    # Initialize centralized state on first visit with Business Dashboard as main landing page
    if "active_bundle" not in st.session_state:
        st.session_state["active_bundle"] = get_cached_default_bundle(model, metadata)
        st.session_state["last_batch_results"] = st.session_state["active_bundle"]["results_df"]
    if "show_onboarding" not in st.session_state:
        st.session_state["show_onboarding"] = False
    if "nav_radio" not in st.session_state:
        st.session_state["nav_radio"] = "Business Dashboard"
    if "_pending_nav_page" in st.session_state:
        st.session_state["nav_radio"] = st.session_state.pop("_pending_nav_page")

    active_bundle = st.session_state["active_bundle"]

    with st.sidebar:
        st.markdown("## Churn Analytics")
        st.caption("Customer retention & risk workspace")

        page = st.radio(
            "Navigation",
            options=NAV_OPTIONS,
            format_func=lambda opt: NAV_LABELS.get(opt, opt),
            key="nav_radio",
            on_change=_on_nav_change,
            label_visibility="collapsed",
        )

        st.divider()
        st.markdown("**Active Dataset**")
        st.markdown(
            '<div class="noir-sidebar-card">'
            f'<div class="noir-sidebar-label">Dataset</div><div class="noir-sidebar-val">{html.escape(str(active_bundle["dataset_name"]))}</div>'
            f'<div class="noir-sidebar-label">Records</div><div class="noir-sidebar-val">{active_bundle["valid_rows"]:,} customers</div>'
            "</div>",
            unsafe_allow_html=True,
        )

        if st.button(
            "Replace Dataset",
            key="sidebar_replace_btn",
            type="primary",
            width="stretch",
            help="Upload a new customer CSV (up to 50 MB / 250,000 records)",
        ):
            st.session_state["_confirm_reset_pending"] = False
            st.session_state["show_onboarding"] = True
            st.rerun()

        can_reset = active_bundle["source_type"] == "custom" or st.session_state.get("show_onboarding", False)
        if st.session_state.get("_confirm_reset_pending", False):
            st.warning("Restore the built-in 7,043 customer dataset?")
            rc1, rc2 = st.columns(2)
            with rc1:
                if st.button(
                    "Yes, Reset",
                    key="sidebar_confirm_reset_btn",
                    type="primary",
                    width="stretch",
                ):
                    _activate_default_bundle(model, metadata)
                    st.rerun()
            with rc2:
                if st.button("Cancel", key="sidebar_cancel_reset_btn", width="stretch"):
                    st.session_state["_confirm_reset_pending"] = False
                    st.rerun()
        else:
            if st.button(
                "Reset to Default",
                key="sidebar_reset_default_btn",
                disabled=not can_reset,
                width="stretch",
                help="Return to the built-in 7,043 Telco customer dataset",
            ):
                st.session_state["_confirm_reset_pending"] = True
                st.rerun()

    # Render Onboarding screen or the selected analytics page using the centralized active_bundle
    if st.session_state.get("show_onboarding", False):
        render_dataset_onboarding(
            model=model,
            metadata=metadata,
            default_cleaned_df=default_cleaned_df,
            active_bundle=active_bundle,
            on_activate_bundle=_activate_bundle,
            on_load_default=lambda: _activate_default_bundle(model, metadata),
            on_cancel_replace=lambda: st.session_state.__setitem__("show_onboarding", False),
        )
        return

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
