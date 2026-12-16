"""Simplified Customer Risk Segmentation view with collapsed Risk Settings."""

import logging
from typing import Any, Dict
import numpy as np
import plotly.express as px
import streamlit as st

logger = logging.getLogger("churn_analytics")

from app.theme import (
    NOIR_THEME,
    build_binned_distribution_figure,
    render_active_dataset_banner,
    render_workspace_header,
    style_prediction_results_table,
)
from src.batch_analytics import (
    build_prediction_display_table,
    filter_batch_results,
    paginate_dataframe,
)
from src.inference import (
    RISK_ORDER,
    assign_risk_segment,
    sanitize_csv_export,
    summarize_risk_segments,
)


RISK_COLORS = {
    "Low Risk": NOIR_THEME["risk_low"],
    "Medium Risk": NOIR_THEME["risk_medium"],
    "High Risk": NOIR_THEME["risk_high"],
}

RISK_DESCRIPTIONS = {
    "Low Risk": "Stable accounts (standard engagement)",
    "Medium Risk": "Watchlist accounts (targeted outreach)",
    "High Risk": "Urgent attention (priority retention)",
}


def _step_risk_page(delta: int, total_pages: int) -> None:
    """Move segmentation detail table page cursor safely."""
    cur = int(st.session_state.get("risk_seg_page", 1))
    st.session_state["risk_seg_page"] = min(max(1, cur + delta), max(1, total_pages))


def render_risk_segmentation(
    model: Any,
    metadata: Dict[str, Any],
    active_bundle: Dict[str, Any],
) -> None:
    """Render Low, Medium, and High customer risk tiers with expandable threshold settings."""
    render_workspace_header(
        title="Customer Risk Segmentation",
        description="Group customers into Low, Medium, and High retention priority tiers.",
        status_text=f"{int(active_bundle.get('valid_rows', 0)):,} customers segmented",
        status_ok=True,
    )

    if not active_bundle or active_bundle.get("results_df") is None or active_bundle["results_df"].empty:
        st.warning("No customer records are available in the active dataset.")
        return

    render_active_dataset_banner(active_bundle)
    cohort_df = active_bundle["results_df"].copy()
    probs = cohort_df["Churn_Probability"].to_numpy(dtype=float)

    low_threshold = float(st.session_state.get("risk_seg_low_slider", 0.30))
    high_threshold = float(st.session_state.get("risk_seg_high_slider", 0.60))
    if high_threshold <= low_threshold:
        high_threshold = round(min(low_threshold + 0.05, 0.95), 2)

    # Expandable Risk Settings (keeps sliders & secondary filters tucked cleanly away)
    with st.expander("Risk Settings", expanded=False):
        st.caption(
            "Thresholds sort customers into **Low Risk**, **Medium Risk**, and **High Risk** outreach tiers "
            "based on predicted churn probability. Adjusting cutoffs updates all group counts immediately—these "
            "categories guide retention priorities and do not guarantee individual outcomes."
        )
        ctrl_col1, ctrl_col2 = st.columns(2)
        with ctrl_col1:
            low_threshold = st.slider(
                "Low / Medium Risk Cutoff",
                min_value=0.05,
                max_value=0.75,
                value=low_threshold,
                step=0.05,
                key="risk_seg_low_slider",
                help="Customers below this probability fall into Low Risk.",
            )
        with ctrl_col2:
            min_high = round(min(low_threshold + 0.05, 0.95), 2)
            default_high = max(high_threshold, min_high)
            high_threshold = st.slider(
                "Medium / High Risk Cutoff",
                min_value=min_high,
                max_value=0.95,
                value=default_high,
                step=0.05,
                key="risk_seg_high_slider",
                help="Customers at or above this probability enter High Risk.",
            )

        contracts = sorted(cohort_df["Contract"].dropna().astype(str).unique().tolist())
        f1, f2, f3 = st.columns([1.2, 1.2, 1.6])
        with f1:
            sel_tiers = st.multiselect(
                "Risk tiers shown",
                options=RISK_ORDER,
                default=RISK_ORDER,
                key="risk_seg_filter_tiers",
            )
        with f2:
            sel_contracts = st.multiselect(
                "Contract type",
                options=contracts,
                default=contracts,
                key="risk_seg_filter_contracts",
            )
        with f3:
            search_q = st.text_input(
                "Search customer",
                placeholder="Filter by ID or service details...",
                key="risk_seg_search",
            )

    try:
        segments = assign_risk_segment(probs, low_threshold=low_threshold, high_threshold=high_threshold)
    except ValueError as err:
        st.error(f"Invalid risk threshold configuration: {err}")
        return

    cohort_df["Churn_Probability"] = np.round(probs, 4)
    cohort_df["Risk_Category"] = segments
    summary_df = summarize_risk_segments(segments)

    # 1. Three clear risk group KPI cards
    k1, k2, k3 = st.columns(3)
    cut_text = {
        "Low Risk": f"< {low_threshold:.0%} risk",
        "Medium Risk": f"{low_threshold:.0%}–{high_threshold:.0%} risk",
        "High Risk": f"≥ {high_threshold:.0%} risk",
    }
    for col_widget, tier_name in zip([k1, k2, k3], RISK_ORDER):
        row = summary_df[summary_df["risk_segment"] == tier_name].iloc[0]
        col_widget.metric(
            f"{tier_name} ({cut_text[tier_name]})",
            f"{int(row['customer_count']):,} ({row['percentage']:.1f}%)",
            RISK_DESCRIPTIONS[tier_name],
            delta_color="off",
        )

    # 2. Risk distribution charts
    chart_left, chart_right = st.columns(2)
    with chart_left:
        summary_df["Label"] = summary_df.apply(
            lambda r: f"{int(r['customer_count']):,} ({r['percentage']:.1f}%)", axis=1
        )
        fig_seg = px.bar(
            summary_df,
            x="risk_segment",
            y="customer_count",
            color="risk_segment",
            color_discrete_map=RISK_COLORS,
            text="Label",
            title="Customers by Risk Tier",
        )
        fig_seg.update_traces(textposition="outside")
        fig_seg.update_layout(
            showlegend=False,
            xaxis_title="",
            yaxis_title="Customers",
            yaxis_range=[0, max(summary_df["customer_count"].max(), 1) * 1.18],
        )
        st.plotly_chart(fig_seg, width="stretch")

    with chart_right:
        fig_hist = build_binned_distribution_figure(
            df=cohort_df,
            value_col="Churn_Probability",
            group_col="Risk_Category",
            color_map=RISK_COLORS,
            category_order=RISK_ORDER,
            nbins=25,
            title="Churn Probability Across Risk Tiers",
            xaxis_title="Predicted Churn Probability",
            yaxis_title="Customers",
            histnorm="count",
            barmode="stack",
            opacity=0.88,
        )
        fig_hist.add_vline(x=low_threshold, line_dash="dash", line_color=NOIR_THEME["accent_soft"])
        fig_hist.add_vline(x=high_threshold, line_dash="dash", line_color=NOIR_THEME["accent_soft"])
        st.plotly_chart(fig_hist, width="stretch")

    # 3. Filtered Customer List + Pagination
    filtered_seg_df = filter_batch_results(
        cohort_df,
        contracts=sel_contracts,
        risk_categories=sel_tiers,
        search_query=search_q,
    )

    cur_page = int(st.session_state.get("risk_seg_page", 1))
    seg_slice, seg_page_info = paginate_dataframe(filtered_seg_df, page=cur_page, page_size=15)
    st.session_state["risk_seg_page"] = seg_page_info["page"]

    p_info, p_prev, p_lbl, p_next = st.columns([3.0, 0.7, 1.0, 0.7])
    with p_info:
        st.caption(
            f"Showing **{seg_page_info['start_row']:,}–{seg_page_info['end_row']:,}** of "
            f"**{seg_page_info['total_rows']:,}** customers in selected tiers"
        )
    with p_prev:
        st.button(
            "Prev",
            key="risk_seg_prev_btn",
            disabled=seg_page_info["page"] <= 1,
            on_click=_step_risk_page,
            args=(-1, seg_page_info["total_pages"]),
            width="stretch",
        )
    with p_lbl:
        st.markdown(
            f"<div style='text-align:center; padding-top:0.45rem; color:{NOIR_THEME['accent_soft']}; font-size:0.86rem;'>"
            f"Page {seg_page_info['page']} / {seg_page_info['total_pages']}</div>",
            unsafe_allow_html=True,
        )
    with p_next:
        st.button(
            "Next",
            key="risk_seg_next_btn",
            disabled=seg_page_info["page"] >= seg_page_info["total_pages"],
            on_click=_step_risk_page,
            args=(1, seg_page_info["total_pages"]),
            width="stretch",
        )

    if seg_slice.empty:
        st.info("No customers match the active Risk Settings filters.")
    else:
        seg_display = build_prediction_display_table(seg_slice)
        st.dataframe(style_prediction_results_table(seg_display), width="stretch", hide_index=True)

    # 4. Single prominent Export button preserving active risk tiers
    try:
        risk_cache_key = (active_bundle.get("dataset_key"), round(low_threshold, 2), round(high_threshold, 2))
        if st.session_state.get("_risk_all_csv_cache_key") != risk_cache_key:
            st.session_state["_risk_all_csv_cache_bytes"] = (
                sanitize_csv_export(cohort_df).to_csv(index=False).encode("utf-8")
            )
            st.session_state["_risk_all_csv_cache_key"] = risk_cache_key

        all_risk_csv = st.session_state["_risk_all_csv_cache_bytes"]
        if len(filtered_seg_df) == len(cohort_df) and not search_q.strip():
            export_bytes = all_risk_csv
        else:
            export_bytes = sanitize_csv_export(filtered_seg_df).to_csv(index=False).encode("utf-8")
    except Exception:
        logger.exception("Failed to prepare segmented CSV export bytes.")
        st.error("Unable to prepare segmented CSV export right now. Please try again.")
        return

    st.download_button(
        label=f"Download Segmented Customers ({len(filtered_seg_df):,} rows)",
        data=export_bytes,
        file_name="churn_risk_segments.csv",
        mime="text/csv",
        type="primary",
        disabled=filtered_seg_df.empty,
        width="stretch",
        key="risk_download_filtered_btn",
        help="Downloads customers and their assigned Low / Medium / High Risk segments as UTF-8 CSV.",
    )
