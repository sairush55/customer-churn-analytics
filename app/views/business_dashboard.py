"""Business Dashboard main landing page connected to the active dataset."""

from typing import Any, Dict, Union
import pandas as pd
import plotly.express as px
import streamlit as st

from app.theme import (
    NOIR_THEME,
    build_binned_distribution_figure,
    render_active_dataset_banner,
    render_section_header,
    render_workspace_header,
)
from src.inference import RISK_ORDER
from src.schema import TARGET_COLUMN


CHURN_COLORS = {"No": NOIR_THEME["risk_low"], "Yes": NOIR_THEME["risk_high"]}
COMPARE_COLORS = {"Actual Labels": "#CBD5E1", "Model Predictions": NOIR_THEME["accent_primary"]}
RISK_COLORS = {
    "Low Risk": NOIR_THEME["risk_low"],
    "Medium Risk": NOIR_THEME["risk_medium"],
    "High Risk": NOIR_THEME["risk_high"],
}


def _safe_group_rate(df: pd.DataFrame, group_col: str, target_col: str) -> pd.DataFrame:
    """Compute positive ('Yes') count, total, and percentage by category cleanly."""
    ct = pd.crosstab(df[group_col], df[target_col])
    for col in ("No", "Yes"):
        if col not in ct.columns:
            ct[col] = 0
    ct = ct[["No", "Yes"]].copy()
    ct["Total"] = ct["No"] + ct["Yes"]
    ct["Churn Rate (%)"] = (ct["Yes"] / ct["Total"].clip(lower=1) * 100.0).round(2)
    return ct


def render_business_dashboard(active_input: Union[Dict[str, Any], pd.DataFrame]) -> None:
    """Render clean executive KPIs, churn breakdowns, risk tiers, and billing/tenure charts."""
    if isinstance(active_input, pd.DataFrame):
        df = active_input
        bundle = None
        has_actual = (
            not df.empty
            and TARGET_COLUMN in df.columns
            and set(df[TARGET_COLUMN].dropna().astype(str).str.strip().unique()).issubset({"Yes", "No"})
        )
        has_predicted = not df.empty and "Predicted_Churn" in df.columns
        dataset_name = "Provided Dataset"
    elif isinstance(active_input, dict):
        bundle = active_input
        df = bundle.get("results_df", pd.DataFrame())
        has_actual = bool(bundle.get("has_actual_labels", False))
        has_predicted = not df.empty and "Predicted_Churn" in df.columns
        dataset_name = str(bundle.get("dataset_name", "Active Dataset"))
    else:
        st.warning("No customer dataset is loaded. Use Replace Dataset in the sidebar to upload a CSV.")
        return

    total_customers = len(df) if isinstance(df, pd.DataFrame) else 0
    render_workspace_header(
        title="Business Dashboard",
        description=f"Customer retention overview and churn risk summary for {dataset_name}.",
        status_text=f"{total_customers:,} customers active",
        status_ok=total_customers > 0,
    )

    just_loaded = st.session_state.pop("_dataset_just_loaded", None)
    if just_loaded:
        st.success(just_loaded)

    if bundle is not None:
        render_active_dataset_banner(bundle)

    if df is None or df.empty:
        st.warning("No customer records are available to display.")
        return

    required_cols = {"Contract", "PaymentMethod", "MonthlyCharges", "tenure"}
    missing_cols = sorted(required_cols - set(df.columns))
    if missing_cols:
        st.error(f"Dataset is missing required column(s): {', '.join(missing_cols)}")
        return

    if not has_actual and not has_predicted:
        st.error("Dataset has neither actual `Churn` labels nor `Predicted_Churn` predictions.")
        return

    pred_churn_cnt = int((df["Predicted_Churn"] == "Yes").sum()) if has_predicted else int((df[TARGET_COLUMN] == "Yes").sum())
    pred_churn_rate = (pred_churn_cnt / total_customers * 100.0) if total_customers > 0 else 0.0
    high_risk_cnt = (
        int((df["Risk_Category"] == "High Risk").sum())
        if "Risk_Category" in df.columns
        else int((df["Churn_Probability"] >= 0.60).sum()) if "Churn_Probability" in df.columns else 0
    )
    high_risk_pct = (high_risk_cnt / total_customers * 100.0) if total_customers > 0 else 0.0

    # 1. Four clean Executive KPI cards
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Total Customers",
        f"{total_customers:,}",
        "Active dataset cohort",
        delta_color="off",
        help="Total valid customer records in the currently loaded dataset.",
    )
    k2.metric(
        "Predicted Churners",
        f"{pred_churn_cnt:,}",
        f"{total_customers - pred_churn_cnt:,} predicted retained",
        delta_color="off",
        help="Customers flagged by the saved XGBoost model as likely to leave (Yes).",
    )
    k3.metric(
        "Predicted Churn Rate",
        f"{pred_churn_rate:.2f}%",
        "Model risk rate" if not has_actual else f"Actual: {(df[TARGET_COLUMN].astype(str).str.strip() == 'Yes').mean():.2%}",
        delta_color="off",
        help="Percentage of customers predicted as churners by the model.",
    )
    k4.metric(
        "High-Risk Customers",
        f"{high_risk_cnt:,}",
        f"{high_risk_pct:.2f}% of cohort",
        delta_color="off",
        help="Customers with predicted churn probability of 60% or higher.",
    )

    if has_actual:
        actual_yes = int((df[TARGET_COLUMN].astype(str).str.strip() == "Yes").sum())
        st.caption(
            f"Note: Historical `Churn` labels in this file show **{actual_yes:,} actual churners "
            f"({actual_yes / total_customers:.2%})**, displayed separately from model predictions below."
        )

    # 2. Primary Business Charts (Row 1: Actual vs Predicted + Contract Type)
    render_section_header("Churn Overview & Contract Risk")
    c_left, c_right = st.columns(2)

    with c_left:
        if has_actual and has_predicted:
            actual_series = df[TARGET_COLUMN].astype(str).str.strip()
            actual_yes_cnt = int((actual_series == "Yes").sum())
            actual_no_cnt = int((actual_series == "No").sum())
            pred_no_cnt = total_customers - pred_churn_cnt

            comp_df = pd.DataFrame(
                [
                    {"Source": "Actual Labels", "Status": "Retained (No)", "Count": actual_no_cnt},
                    {"Source": "Actual Labels", "Status": "Churned (Yes)", "Count": actual_yes_cnt},
                    {"Source": "Model Predictions", "Status": "Retained (No)", "Count": pred_no_cnt},
                    {"Source": "Model Predictions", "Status": "Churned (Yes)", "Count": pred_churn_cnt},
                ]
            )
            comp_df["Label"] = comp_df["Count"].map(lambda v: f"{int(v):,}")
            fig_churn = px.bar(
                comp_df,
                x="Status",
                y="Count",
                color="Source",
                barmode="group",
                color_discrete_map=COMPARE_COLORS,
                text="Label",
                title="Actual vs. Predicted Churn",
            )
            fig_churn.update_traces(textposition="outside")
            fig_churn.update_layout(yaxis_range=[0, max(comp_df["Count"].max(), 1) * 1.18], xaxis_title="")
        else:
            pred_no_cnt = total_customers - pred_churn_cnt
            pred_dist = pd.DataFrame(
                [
                    {"Status": "No", "Display": "Retained (No)", "Count": pred_no_cnt},
                    {"Status": "Yes", "Display": "Predicted Churn (Yes)", "Count": pred_churn_cnt},
                ]
            )
            pred_dist["Label"] = pred_dist.apply(
                lambda r: f"{int(r['Count']):,} ({int(r['Count']) / max(total_customers, 1):.1%})", axis=1
            )
            fig_churn = px.bar(
                pred_dist,
                x="Display",
                y="Count",
                color="Status",
                color_discrete_map=CHURN_COLORS,
                text="Label",
                title="Predicted Churn Distribution",
            )
            fig_churn.update_traces(textposition="outside")
            fig_churn.update_layout(
                showlegend=False,
                yaxis_range=[0, max(pred_dist["Count"].max(), 1) * 1.18],
                xaxis_title="",
            )
        st.plotly_chart(fig_churn, width="stretch")

    with c_right:
        analysis_col = "Predicted_Churn" if has_predicted else TARGET_COLUMN
        contract_pred = _safe_group_rate(df, "Contract", analysis_col)
        if has_actual and has_predicted:
            contract_act = _safe_group_rate(df, "Contract", TARGET_COLUMN)
            contract_rows = []
            for cname in contract_act.index:
                contract_rows.append(
                    {"Contract": cname, "Source": "Actual Labels", "Churn Rate (%)": float(contract_act.loc[cname, "Churn Rate (%)"])}
                )
                contract_rows.append(
                    {"Contract": cname, "Source": "Model Predictions", "Churn Rate (%)": float(contract_pred.loc[cname, "Churn Rate (%)"])}
                )
            contract_df = pd.DataFrame(contract_rows)
            fig_contract = px.bar(
                contract_df,
                x="Contract",
                y="Churn Rate (%)",
                color="Source",
                barmode="group",
                color_discrete_map=COMPARE_COLORS,
                text=contract_df["Churn Rate (%)"].map(lambda v: f"{v:.1f}%"),
                title="Churn by Contract Type (Actual vs. Predicted)",
            )
            fig_contract.update_traces(textposition="outside")
            fig_contract.update_layout(yaxis_range=[0, max(contract_df["Churn Rate (%)"].max(), 1) * 1.22])
        else:
            contract_df = contract_pred.sort_values("Churn Rate (%)", ascending=False).reset_index()
            fig_contract = px.bar(
                contract_df,
                x="Contract",
                y="Churn Rate (%)",
                color="Churn Rate (%)",
                color_continuous_scale="YlOrRd",
                text=contract_df["Churn Rate (%)"].map(lambda v: f"{v:.1f}%"),
                title="Predicted Churn Rate by Contract Type",
            )
            fig_contract.update_traces(textposition="outside")
            fig_contract.update_layout(
                coloraxis_showscale=False,
                yaxis_range=[0, max(contract_df["Churn Rate (%)"].max(), 1) * 1.22],
            )
        st.plotly_chart(fig_contract, width="stretch")

    # 3. Row 2: Risk Distribution + Monthly Charges / Tenure Insights
    r_left, r_right = st.columns(2)
    with r_left:
        if "Risk_Category" in df.columns:
            risk_counts = (
                df["Risk_Category"]
                .value_counts()
                .reindex(RISK_ORDER, fill_value=0)
                .rename_axis("Risk Tier")
                .reset_index(name="Customers")
            )
            risk_counts["Label"] = risk_counts.apply(
                lambda r: f"{int(r['Customers']):,} ({int(r['Customers']) / max(total_customers, 1):.1%})",
                axis=1,
            )
            fig_risk = px.bar(
                risk_counts,
                x="Risk Tier",
                y="Customers",
                color="Risk Tier",
                color_discrete_map=RISK_COLORS,
                text="Label",
                title="Customer Risk Distribution",
            )
            fig_risk.update_traces(textposition="outside")
            fig_risk.update_layout(
                showlegend=False,
                yaxis_range=[0, max(risk_counts["Customers"].max(), 1) * 1.18],
                xaxis_title="",
            )
            st.plotly_chart(fig_risk, width="stretch")
        else:
            st.info("Customer risk distribution is available once records are scored by the model.")

    with r_right:
        dist_col = TARGET_COLUMN if has_actual else "Predicted_Churn"
        dist_label = "Actual Churn" if has_actual else "Predicted Churn"
        fig_monthly = build_binned_distribution_figure(
            df=df,
            value_col="MonthlyCharges",
            group_col=dist_col,
            color_map=CHURN_COLORS,
            category_order=["No", "Yes"],
            nbins=28,
            title=f"Monthly Charges Insights ({dist_label})",
            xaxis_title="Monthly Charges ($)",
            yaxis_title="Density",
            histnorm="probability density",
            barmode="overlay",
            opacity=0.62,
        )
        st.plotly_chart(fig_monthly, width="stretch")

    # 4. Expandable Tenure & Payment Takeaways (keeps primary dashboard concise & scrollable without bloat)
    with st.expander("Explore Tenure & Payment Insights", expanded=False):
        t_left, t_right = st.columns(2)
        with t_left:
            fig_tenure = build_binned_distribution_figure(
                df=df,
                value_col="tenure",
                group_col=dist_col,
                color_map=CHURN_COLORS,
                category_order=["No", "Yes"],
                nbins=24,
                title=f"Customer Tenure Insights ({dist_label})",
                xaxis_title="Tenure (Months)",
                yaxis_title="Density",
                histnorm="probability density",
                barmode="overlay",
                opacity=0.62,
            )
            st.plotly_chart(fig_tenure, width="stretch")

        with t_right:
            pay_ct = _safe_group_rate(df, "PaymentMethod", dist_col).sort_values("Churn Rate (%)", ascending=True).reset_index()
            fig_pay = px.bar(
                pay_ct,
                x="Churn Rate (%)",
                y="PaymentMethod",
                orientation="h",
                color="Churn Rate (%)",
                color_continuous_scale="YlOrRd",
                text=pay_ct["Churn Rate (%)"].map(lambda v: f"{v:.1f}%"),
                title=f"Churn Rate by Payment Method ({dist_label})",
            )
            fig_pay.update_traces(textposition="outside")
            fig_pay.update_layout(
                coloraxis_showscale=False,
                xaxis_range=[0, max(pay_ct["Churn Rate (%)"].max(), 1) * 1.25],
                yaxis_title="",
            )
            st.plotly_chart(fig_pay, width="stretch")

        top_contract = _safe_group_rate(df, "Contract", dist_col).sort_values("Churn Rate (%)", ascending=False)
        med_t_yes = df.loc[df[dist_col] == "Yes", "tenure"].median()
        med_t_no = df.loc[df[dist_col] == "No", "tenure"].median()
        med_mc_yes = df.loc[df[dist_col] == "Yes", "MonthlyCharges"].median()
        med_mc_no = df.loc[df[dist_col] == "No", "MonthlyCharges"].median()

        tenure_summary = (
            f"Churners stay a median of **{med_t_yes:.0f} months** vs. **{med_t_no:.0f} months** for retained customers."
            if pd.notna(med_t_yes) and pd.notna(med_t_no)
            else "Tenure comparison requires both churned and retained groups."
        )
        charges_summary = (
            f"Median monthly spend is **${med_mc_yes:.2f}** for churners vs. **${med_mc_no:.2f}** for retained customers."
            if pd.notna(med_mc_yes) and pd.notna(med_mc_no)
            else "Monthly charge comparison requires both groups."
        )
        st.info(
            f"**Key Takeaways ({dist_label}):** "
            f"`{top_contract.index[0]}` contracts show the highest churn rate ({top_contract.iloc[0]['Churn Rate (%)']:.1f}%). "
            f"{tenure_summary} {charges_summary}"
        )
