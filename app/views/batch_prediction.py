"""Streamlined Batch Customer Prediction workspace connected to the active dataset."""

import logging
from typing import Any, Dict, Tuple
import pandas as pd
import streamlit as st

logger = logging.getLogger("churn_analytics")

from app.theme import (
    NOIR_THEME,
    render_active_dataset_banner,
    render_workspace_header,
    style_prediction_results_table,
)
from src.batch_analytics import (
    build_prediction_display_table,
    compute_batch_summary_metrics,
    filter_batch_results,
    paginate_dataframe,
)
from src.inference import RISK_ORDER, sanitize_csv_export


def _get_filter_bounds(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute default filter options and numeric bounds from scored records."""
    contracts = sorted(df["Contract"].dropna().astype(str).unique().tolist())
    internets = sorted(df["InternetService"].dropna().astype(str).unique().tolist())
    payments = sorted(df["PaymentMethod"].dropna().astype(str).unique().tolist())
    risks = [r for r in RISK_ORDER if r in set(df["Risk_Category"].tolist())] or list(RISK_ORDER)

    return {
        "contracts": contracts,
        "internets": internets,
        "payments": payments,
        "risks": risks,
        "tenure_range": (int(df["tenure"].min()), int(df["tenure"].max())),
        "monthly_range": (
            float(round(float(df["MonthlyCharges"].min()), 2)),
            float(round(float(df["MonthlyCharges"].max()), 2)),
        ),
    }


def _reset_filters_state(defaults: Dict[str, Any]) -> None:
    """Reset Batch Prediction filters, search input, and pagination cursor."""
    st.session_state["batch_filter_contract"] = list(defaults["contracts"])
    st.session_state["batch_filter_internet"] = list(defaults["internets"])
    st.session_state["batch_filter_payment"] = list(defaults["payments"])
    st.session_state["batch_filter_risk"] = list(defaults["risks"])
    st.session_state["batch_filter_tenure"] = defaults["tenure_range"]
    st.session_state["batch_filter_monthly"] = defaults["monthly_range"]
    st.session_state["batch_results_search"] = ""
    st.session_state["batch_results_page"] = 1


def _step_page(key: str, delta: int, total_pages: int) -> None:
    """Update a pagination page cursor safely within [1, total_pages]."""
    current = int(st.session_state.get(key, 1))
    st.session_state[key] = min(max(1, current + delta), max(1, total_pages))


def _render_pagination_bar(key_prefix: str, page_info: Dict[str, int]) -> None:
    """Render compact pagination controls above the customer prediction table."""
    c_info, c_size, c_prev, c_page, c_next = st.columns([2.7, 1.1, 0.7, 1.0, 0.7])
    page_key = f"{key_prefix}_page"
    size_key = f"{key_prefix}_page_size"

    with c_info:
        if page_info["total_rows"] > 0:
            st.caption(
                f"Showing **{page_info['start_row']:,}–{page_info['end_row']:,}** of "
                f"**{page_info['total_rows']:,}** customers"
            )
        else:
            st.caption("Showing **0** matching customers")

    with c_size:
        st.selectbox(
            "Rows per page",
            options=[10, 25, 50, 100],
            index=0,
            key=size_key,
            label_visibility="collapsed",
        )

    with c_prev:
        st.button(
            "Prev",
            key=f"{key_prefix}_prev_btn",
            disabled=page_info["page"] <= 1,
            on_click=_step_page,
            args=(page_key, -1, page_info["total_pages"]),
            width="stretch",
        )

    with c_page:
        st.markdown(
            f"<div style='text-align:center; padding-top:0.45rem; color:{NOIR_THEME['accent_soft']}; font-size:0.86rem;'>"
            f"Page {page_info['page']} / {page_info['total_pages']}</div>",
            unsafe_allow_html=True,
        )

    with c_next:
        st.button(
            "Next",
            key=f"{key_prefix}_next_btn",
            disabled=page_info["page"] >= page_info["total_pages"],
            on_click=_step_page,
            args=(page_key, 1, page_info["total_pages"]),
            width="stretch",
        )


def render_batch_prediction(
    model: Any,
    metadata: Dict[str, Any],
    active_bundle: Dict[str, Any],
) -> None:
    """Render clean Batch Customer Prediction table, search, collapsed advanced filters, and single CSV export."""
    if isinstance(active_bundle, pd.DataFrame):
        if active_bundle.empty:
            render_workspace_header(
                title="Batch Customer Prediction",
                description="Review churn predictions across every customer record in your active dataset.",
                status_text="No active records",
                status_ok=False,
            )
            st.warning("No active dataset is loaded. Use Replace Dataset in the sidebar to upload a CSV.")
            return
        from src.dataset_manager import process_dataset_bundle

        active_bundle = process_dataset_bundle(
            model=model,
            raw_df=active_bundle,
            dataset_name="Provided Dataset",
            source_type="custom",
            metadata=metadata,
        )

    if not active_bundle or active_bundle.get("results_df") is None or active_bundle["results_df"].empty:
        render_workspace_header(
            title="Batch Customer Prediction",
            description="Review churn predictions across every customer record in your active dataset.",
            status_text="No active records",
            status_ok=False,
        )
        st.warning("No active dataset is loaded. Use Replace Dataset in the sidebar to upload a CSV.")
        return

    results_df: pd.DataFrame = active_bundle["results_df"]
    invalid_df: pd.DataFrame = active_bundle.get("invalid_df", pd.DataFrame())
    valid_count = len(results_df)

    render_workspace_header(
        title="Batch Customer Prediction",
        description="Search, filter, inspect, and export churn predictions for the active customer list.",
        status_text=f"{valid_count:,} records scored",
        status_ok=model is not None,
    )
    render_active_dataset_banner(active_bundle)

    if not invalid_df.empty:
        with st.expander(f"Skipped invalid records ({len(invalid_df):,})", expanded=False):
            st.dataframe(invalid_df, width="stretch", hide_index=True)

    # Reset filter defaults cleanly whenever active dataset changes
    dataset_key = active_bundle.get("dataset_key")
    defaults = _get_filter_bounds(results_df)
    if st.session_state.get("_batch_bound_dataset_key") != dataset_key:
        _reset_filters_state(defaults)
        st.session_state["_batch_bound_dataset_key"] = dataset_key

    for k, default_val in [
        ("batch_filter_contract", list(defaults["contracts"])),
        ("batch_filter_internet", list(defaults["internets"])),
        ("batch_filter_payment", list(defaults["payments"])),
        ("batch_filter_risk", list(defaults["risks"])),
        ("batch_filter_tenure", defaults["tenure_range"]),
        ("batch_filter_monthly", defaults["monthly_range"]),
    ]:
        if k not in st.session_state:
            st.session_state[k] = default_val

    # 1. Search + compact primary risk filter (keep advanced filters collapsed)
    s_col, r_col = st.columns([2.2, 1.4])
    with s_col:
        res_search = st.text_input(
            "Search customers",
            placeholder="Search by customer ID, contract, or risk tier...",
            key="batch_results_search",
        )
    with r_col:
        sel_risks = st.multiselect(
            "Risk level",
            options=defaults["risks"],
            key="batch_filter_risk",
        )

    with st.expander("Advanced Filters", expanded=False):
        af1, af2, af3 = st.columns(3)
        with af1:
            sel_contracts = st.multiselect(
                "Contract type",
                options=defaults["contracts"],
                key="batch_filter_contract",
            )
        with af2:
            sel_internets = st.multiselect(
                "Internet service",
                options=defaults["internets"],
                key="batch_filter_internet",
            )
        with af3:
            sel_payments = st.multiselect(
                "Payment method",
                options=defaults["payments"],
                key="batch_filter_payment",
            )

        af4, af5, af6 = st.columns([1.4, 1.4, 0.9])
        with af4:
            min_t, max_t = defaults["tenure_range"]
            if min_t < max_t:
                sel_tenure: Tuple[int, int] = st.slider(
                    "Tenure (months)",
                    min_value=min_t,
                    max_value=max_t,
                    key="batch_filter_tenure",
                )
            else:
                st.text_input("Tenure (months)", value=f"{min_t} mo", disabled=True)
                sel_tenure = (min_t, max_t)
        with af5:
            min_mc, max_mc = defaults["monthly_range"]
            if min_mc < max_mc:
                sel_monthly: Tuple[float, float] = st.slider(
                    "Monthly charges ($)",
                    min_value=min_mc,
                    max_value=max_mc,
                    key="batch_filter_monthly",
                )
            else:
                st.text_input("Monthly charges ($)", value=f"${min_mc:.2f}", disabled=True)
                sel_monthly = (min_mc, max_mc)
        with af6:
            st.markdown("<div style='height:1.72rem;'></div>", unsafe_allow_html=True)
            st.button(
                "Reset Filters",
                key="batch_reset_filters_btn",
                on_click=_reset_filters_state,
                args=(defaults,),
                width="stretch",
            )

    filtered_df = filter_batch_results(
        results_df,
        contracts=sel_contracts,
        internet_services=sel_internets,
        payment_methods=sel_payments,
        tenure_range=sel_tenure,
        monthly_charges_range=sel_monthly,
        risk_categories=sel_risks,
        search_query=res_search,
    )

    # 2. Three crisp business KPIs
    summary = compute_batch_summary_metrics(filtered_df)
    total_shown = max(summary["total_customers"], 1)
    k1, k2, k3 = st.columns(3)
    k1.metric(
        "Total Processed Customers",
        f"{summary['total_customers']:,}",
        f"of {valid_count:,} valid" if len(filtered_df) != valid_count else "All dataset records",
        delta_color="off",
    )
    k2.metric(
        "Predicted Churners",
        f"{summary['predicted_churn']:,}",
        f"{(summary['predicted_churn'] / total_shown * 100.0) if summary['total_customers'] > 0 else 0.0:.1f}% of shown",
        delta_color="off",
    )
    k3.metric(
        "High-Risk Customers",
        f"{summary['high_risk_customers']:,}",
        f"{(summary['high_risk_customers'] / total_shown * 100.0) if summary['total_customers'] > 0 else 0.0:.1f}% (Prob ≥ 60%)",
        delta_color="off",
    )

    # 3. Customer Prediction Table + Pagination
    res_size = int(st.session_state.get("batch_results_page_size", 10))
    res_page = int(st.session_state.get("batch_results_page", 1))
    results_slice, res_page_info = paginate_dataframe(
        filtered_df, page=res_page, page_size=res_size
    )
    st.session_state["batch_results_page"] = res_page_info["page"]

    _render_pagination_bar("batch_results", res_page_info)
    display_table = build_prediction_display_table(results_slice)

    if display_table.empty:
        st.info("No customers match your search or filter selections. Open Advanced Filters to reset.")
    else:
        st.dataframe(
            style_prediction_results_table(display_table),
            width="stretch",
            hide_index=True,
        )

    # 4. Single prominent Export button preserving ALL records & original columns
    try:
        if st.session_state.get("_batch_full_csv_cache_key") != dataset_key:
            st.session_state["_batch_full_csv_cache_bytes"] = (
                sanitize_csv_export(results_df).to_csv(index=False).encode("utf-8")
            )
            st.session_state["_batch_full_csv_cache_key"] = dataset_key
        full_csv = st.session_state["_batch_full_csv_cache_bytes"]
    except Exception:
        logger.exception("Failed to prepare Batch CSV download bytes.")
        st.error("Unable to prepare prediction CSV download right now. Please try again.")
        return

    st.download_button(
        label=f"Download Predictions ({len(results_df):,} records · Full CSV)",
        data=full_csv,
        file_name="churn_predictions_full.csv",
        mime="text/csv",
        type="primary",
        width="stretch",
        key="download_full_csv_btn",
        help="Downloads the complete scored dataset preserving all original customer columns plus predictions.",
    )
