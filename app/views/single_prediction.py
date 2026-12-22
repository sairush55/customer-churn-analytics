"""Simplified Single Customer Prediction view with search, risk summary, and collapsible explanation."""

import logging
from typing import Any, Dict, Optional
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

logger = logging.getLogger("churn_analytics")

from app.theme import (
    NOIR_THEME,
    render_active_dataset_banner,
    render_workspace_header,
)
from src.inference import (
    ALL_FEATURE_COLUMNS,
    CATEGORICAL_OPTIONS,
    assign_risk_segment,
    explain_single_customer_factors,
    predict_single_customer,
)
from src.schema import ID_COLUMN, TARGET_COLUMN


PRESET_PROFILES: Dict[str, Dict[str, Any]] = {
    "Custom / Default": {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 79.50,
        "TotalCharges": 954.00,
    },
    "Sample High-Risk Profile": {
        "gender": "Female",
        "SeniorCitizen": 1,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 2,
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
        "MonthlyCharges": 95.50,
        "TotalCharges": 191.00,
    },
    "Sample Low-Risk Profile": {
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "Yes",
        "tenure": 60,
        "PhoneService": "Yes",
        "MultipleLines": "Yes",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "Yes",
        "DeviceProtection": "Yes",
        "TechSupport": "Yes",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Two year",
        "PaperlessBilling": "No",
        "PaymentMethod": "Bank transfer (automatic)",
        "MonthlyCharges": 55.00,
        "TotalCharges": 3300.00,
    },
}


def _render_prediction_outcome(
    model: Any,
    single_df: pd.DataFrame,
    pred_label: str,
    churn_prob: float,
    risk_tier: str,
    actual_label: Optional[str] = None,
) -> None:
    """Render clean risk decision card, gauge, plain-English note, and collapsible explanation."""
    churn_pct = churn_prob * 100.0

    res_left, res_right = st.columns([1.15, 1.0])
    with res_left:
        m1, m2 = st.columns(2)
        m1.metric(
            "Risk Classification",
            risk_tier,
            f"Prediction: {'Likely Churn' if pred_label == 'Yes' else 'Likely Stay'}",
            delta_color="off",
        )
        m2.metric(
            "Churn Probability",
            f"{churn_pct:.2f}%",
            f"Retention: {100.0 - churn_pct:.2f}%",
            delta_color="off",
        )

        if risk_tier == "High Risk":
            st.error(
                f"**High Risk ({churn_pct:.1f}% churn likelihood):** Recommended for proactive retention outreach."
            )
        elif risk_tier == "Medium Risk":
            st.warning(
                f"**Medium Risk ({churn_pct:.1f}% churn likelihood):** Monitor account engagement and satisfaction."
            )
        else:
            st.success(
                f"**Low Risk ({churn_pct:.1f}% churn likelihood):** Account shows stable retention indicators."
            )

        if actual_label is not None:
            st.caption(f"Recorded historical label in dataset: **{actual_label}** (shown for reference).")
        st.caption(
            "Predicted probabilities estimate risk from historical patterns and do not guarantee future customer behavior."
        )

    with res_right:
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=churn_pct,
                number={"suffix": "%", "valueformat": ".2f", "font": {"size": 30}},
                title={"text": "Estimated Churn Risk"},
                gauge={
                    "bgcolor": "#F8FAFC",
                    "axis": {"range": [0, 100]},
                    "bar": {
                        "color": NOIR_THEME["risk_high"] if churn_pct >= 50 else NOIR_THEME["accent_primary"]
                    },
                    "steps": [
                        {"range": [0, 30], "color": "rgba(22, 163, 74, 0.16)"},
                        {"range": [30, 60], "color": "rgba(217, 119, 6, 0.16)"},
                        {"range": [60, 100], "color": "rgba(220, 38, 38, 0.16)"},
                    ],
                    "threshold": {
                        "line": {"color": NOIR_THEME["text_primary"], "width": 3},
                        "thickness": 0.75,
                        "value": 50,
                    },
                },
            )
        )
        fig_gauge.update_layout(height=250, margin=dict(l=28, r=28, t=50, b=10))
        st.plotly_chart(fig_gauge, width="stretch")

    # Technical TreeSHAP driver chart neatly hidden inside an optional expander
    with st.expander("Why was this customer classified this way?", expanded=False):
        try:
            factors_df = explain_single_customer_factors(model, single_df, top_n=8)
        except Exception as err:
            st.info(f"Feature attribution details unavailable for this model: {err}")
            return

        factors_df["display_label"] = factors_df.apply(
            lambda r: f"{r['feature']} = {r['customer_value']}", axis=1
        )
        plot_df = factors_df.sort_values("abs_contribution", ascending=True)

        f_left, f_right = st.columns([1.35, 1.0])
        with f_left:
            fig_factors = px.bar(
                plot_df,
                x="contribution",
                y="display_label",
                orientation="h",
                color="direction",
                color_discrete_map={
                    "Increases Churn Risk": NOIR_THEME["risk_high"],
                    "Reduces Churn Risk": NOIR_THEME["risk_low"],
                },
                title="Top Contributing Customer Attributes (TreeSHAP)",
            )
            fig_factors.add_vline(x=0, line_dash="dash", line_color=NOIR_THEME["text_secondary"])
            fig_factors.update_layout(
                xaxis_title="Impact on Churn Risk (+ increases, − reduces)",
                yaxis_title="",
                legend_title="",
                height=320,
            )
            st.plotly_chart(fig_factors, width="stretch")

        with f_right:
            table_view = factors_df[["feature", "customer_value", "contribution", "direction"]].copy()
            table_view["direction"] = table_view["direction"].replace(
                {"Increases Churn Risk": "Increases Risk", "Reduces Churn Risk": "Reduces Risk"}
            )
            table_view.columns = ["Attribute", "Value", "Impact", "Effect"]
            st.dataframe(
                table_view.style.format({"Impact": "{:+.4f}"}),
                width="stretch",
                hide_index=True,
            )
            st.caption("Positive impacts raised predicted risk; negative impacts lowered predicted risk.")


def render_single_prediction(
    model: Any,
    metadata: Dict[str, Any],
    active_bundle: Optional[Dict[str, Any]] = None,
) -> None:
    """Render simplified customer lookup and manual single-customer risk scoring."""
    render_workspace_header(
        title="Single Customer Prediction",
        description="Search an existing customer by ID or enter custom account details to check churn risk.",
        status_text=f"{int(active_bundle.get('valid_rows', 0)):,} customers searchable" if active_bundle else "Manual scoring",
        status_ok=model is not None,
    )

    if active_bundle is not None:
        render_active_dataset_banner(active_bundle)

    has_active_rows = (
        active_bundle is not None
        and isinstance(active_bundle.get("results_df"), pd.DataFrame)
        and not active_bundle["results_df"].empty
    )

    mode_options = (
        ["Select from Active Dataset", "Manual Customer Entry"]
        if has_active_rows
        else ["Manual Customer Entry"]
    )
    mode_labels = {
        "Select from Active Dataset": "Search Active Dataset",
        "Manual Customer Entry": "Enter Custom Customer",
    }
    if st.session_state.get("single_prediction_mode") not in mode_options:
        st.session_state.pop("single_prediction_mode", None)
    selected_mode = (
        st.segmented_control(
            "Prediction input mode",
            options=mode_options,
            selection_mode="single",
            required=True,
            default=None if "single_prediction_mode" in st.session_state else mode_options[0],
            format_func=lambda opt: mode_labels.get(opt, opt),
            key="single_prediction_mode",
        )
        or mode_options[0]
    )

    if selected_mode == "Select from Active Dataset" and has_active_rows:
        results_df = active_bundle["results_df"]
        has_id = ID_COLUMN in results_df.columns
        has_actual = bool(active_bundle.get("has_actual_labels", False)) and TARGET_COLUMN in results_df.columns
        total_active = len(results_df)

        search_col, refresh_col = st.columns([3.5, 1.0])
        with search_col:
            search_customer = st.text_input(
                "Search customer by ID",
                placeholder=f"Enter customer ID (or contract/risk) across {total_active:,} customers...",
                key="single_customer_search",
            ).strip()
        with refresh_col:
            st.markdown("<div style='height:1.72rem;'></div>", unsafe_allow_html=True)
            st.button(
                "Refresh Score",
                key="single_refresh_btn",
                width="stretch",
                help="Re-evaluate the selected customer record",
            )

        if search_customer:
            q_lower = search_customer.lower()
            mask = pd.Series(False, index=results_df.index)
            search_cols = [c for c in (ID_COLUMN, "Contract", "Risk_Category") if c in results_df.columns]
            for col in search_cols:
                mask = mask | results_df[col].astype(str).str.lower().str.contains(q_lower, regex=False, na=False)
            matched_positions = results_df.index[mask].tolist()
        else:
            matched_positions = list(range(total_active))

        if not matched_positions:
            st.info(f"No customer matched `{search_customer}`. Clear the search box to browse all customers.")
            return

        window_size = 250
        if len(matched_positions) > window_size:
            total_windows = (len(matched_positions) + window_size - 1) // window_size
            w1, w2 = st.columns([2.5, 1.0])
            with w2:
                win_num = st.number_input(
                    f"Page (1–{total_windows:,})",
                    min_value=1,
                    max_value=total_windows,
                    value=1,
                    step=1,
                    key="single_customer_window",
                    help="Browse customers in slices of 250 or type an exact ID above",
                )
            start_pos = (int(win_num) - 1) * window_size
            end_pos = min(start_pos + window_size, len(matched_positions))
            window_positions = matched_positions[start_pos:end_pos]
        else:
            window_positions = matched_positions
            w1 = st.container()

        window_df = results_df.iloc[window_positions]
        id_vals = window_df[ID_COLUMN].astype(str).tolist() if has_id else [f"Row #{p + 1}" for p in window_positions]
        label_map = {
            pos: f"{cid} · {con} · {int(ten)} mo · ${float(mc):.2f} · {risk}"
            for pos, cid, con, ten, mc, risk in zip(
                window_positions,
                id_vals,
                window_df["Contract"].tolist(),
                window_df["tenure"].tolist(),
                window_df["MonthlyCharges"].tolist(),
                window_df["Risk_Category"].tolist(),
            )
        }

        if st.session_state.get("single_selected_customer_idx") not in label_map:
            st.session_state["single_selected_customer_idx"] = window_positions[0]

        with w1:
            selected_idx = st.selectbox(
                "Select matching customer",
                options=window_positions,
                format_func=lambda idx: label_map.get(idx, f"Row #{idx + 1}"),
                key="single_selected_customer_idx",
            )

        selected_row = results_df.iloc[selected_idx]
        single_input_df = results_df.iloc[[selected_idx]][ALL_FEATURE_COLUMNS]

        # Clear 4-field Customer Snapshot above prediction outcome
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Customer", str(selected_row[ID_COLUMN]) if has_id else f"Row #{selected_idx + 1}")
        s2.metric("Contract", str(selected_row["Contract"]))
        s3.metric("Tenure", f"{int(selected_row['tenure'])} mo")
        s4.metric("Monthly Spend", f"${float(selected_row['MonthlyCharges']):.2f}")

        with st.expander("View full customer attributes (19 fields)", expanded=False):
            st.dataframe(single_input_df, width="stretch", hide_index=True)

        actual_val = str(selected_row[TARGET_COLUMN]) if has_actual else None
        _render_prediction_outcome(
            model=model,
            single_df=single_input_df,
            pred_label=str(selected_row["Predicted_Churn"]),
            churn_prob=float(selected_row["Churn_Probability"]),
            risk_tier=str(selected_row["Risk_Category"]),
            actual_label=actual_val,
        )
        return

    # Manual Customer Entry Mode
    preset_name = st.selectbox(
        "Quick-fill example profile (optional)",
        options=list(PRESET_PROFILES.keys()),
        index=0,
    )
    defaults = PRESET_PROFILES[preset_name]

    with st.form("single_customer_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**Customer Details**")
            gender = st.selectbox(
                "Gender",
                CATEGORICAL_OPTIONS["gender"],
                index=CATEGORICAL_OPTIONS["gender"].index(defaults["gender"]),
            )
            senior_choice = st.selectbox(
                "Senior Citizen",
                options=["No (0)", "Yes (1)"],
                index=int(defaults["SeniorCitizen"]),
            )
            senior_citizen = 1 if senior_choice.endswith("(1)") else 0
            partner = st.selectbox(
                "Partner",
                CATEGORICAL_OPTIONS["Partner"],
                index=CATEGORICAL_OPTIONS["Partner"].index(defaults["Partner"]),
            )
            dependents = st.selectbox(
                "Dependents",
                CATEGORICAL_OPTIONS["Dependents"],
                index=CATEGORICAL_OPTIONS["Dependents"].index(defaults["Dependents"]),
            )

        with col2:
            st.markdown("**Billing & Contract**")
            tenure = st.number_input(
                "Tenure (Months)",
                min_value=0,
                max_value=120,
                value=int(defaults["tenure"]),
                step=1,
            )
            contract = st.selectbox(
                "Contract",
                CATEGORICAL_OPTIONS["Contract"],
                index=CATEGORICAL_OPTIONS["Contract"].index(defaults["Contract"]),
            )
            paperless = st.selectbox(
                "Paperless Billing",
                CATEGORICAL_OPTIONS["PaperlessBilling"],
                index=CATEGORICAL_OPTIONS["PaperlessBilling"].index(defaults["PaperlessBilling"]),
            )
            payment_method = st.selectbox(
                "Payment Method",
                CATEGORICAL_OPTIONS["PaymentMethod"],
                index=CATEGORICAL_OPTIONS["PaymentMethod"].index(defaults["PaymentMethod"]),
            )
            monthly_charges = st.number_input(
                "Monthly Charges ($)",
                min_value=0.0,
                max_value=500.0,
                value=float(defaults["MonthlyCharges"]),
                step=1.0,
                format="%.2f",
            )
            total_charges = st.number_input(
                "Total Charges ($)",
                min_value=0.0,
                max_value=50000.0,
                value=float(defaults["TotalCharges"]),
                step=10.0,
                format="%.2f",
            )

        with col3:
            st.markdown("**Subscribed Services**")
            phone_service = st.selectbox(
                "Phone Service",
                CATEGORICAL_OPTIONS["PhoneService"],
                index=CATEGORICAL_OPTIONS["PhoneService"].index(defaults["PhoneService"]),
            )
            multiple_lines = st.selectbox(
                "Multiple Lines",
                CATEGORICAL_OPTIONS["MultipleLines"],
                index=CATEGORICAL_OPTIONS["MultipleLines"].index(defaults["MultipleLines"]),
            )
            internet_service = st.selectbox(
                "Internet Service",
                CATEGORICAL_OPTIONS["InternetService"],
                index=CATEGORICAL_OPTIONS["InternetService"].index(defaults["InternetService"]),
            )
            online_security = st.selectbox(
                "Online Security",
                CATEGORICAL_OPTIONS["OnlineSecurity"],
                index=CATEGORICAL_OPTIONS["OnlineSecurity"].index(defaults["OnlineSecurity"]),
            )
            online_backup = st.selectbox(
                "Online Backup",
                CATEGORICAL_OPTIONS["OnlineBackup"],
                index=CATEGORICAL_OPTIONS["OnlineBackup"].index(defaults["OnlineBackup"]),
            )
            device_protection = st.selectbox(
                "Device Protection",
                CATEGORICAL_OPTIONS["DeviceProtection"],
                index=CATEGORICAL_OPTIONS["DeviceProtection"].index(defaults["DeviceProtection"]),
            )
            tech_support = st.selectbox(
                "Tech Support",
                CATEGORICAL_OPTIONS["TechSupport"],
                index=CATEGORICAL_OPTIONS["TechSupport"].index(defaults["TechSupport"]),
            )
            streaming_tv = st.selectbox(
                "Streaming TV",
                CATEGORICAL_OPTIONS["StreamingTV"],
                index=CATEGORICAL_OPTIONS["StreamingTV"].index(defaults["StreamingTV"]),
            )
            streaming_movies = st.selectbox(
                "Streaming Movies",
                CATEGORICAL_OPTIONS["StreamingMovies"],
                index=CATEGORICAL_OPTIONS["StreamingMovies"].index(defaults["StreamingMovies"]),
            )

        submitted = st.form_submit_button("Predict Churn", type="primary", width="stretch")

    if submitted:
        if model is None:
            st.error("Saved model pipeline is not available.")
            return

        customer_record = {
            "gender": gender,
            "SeniorCitizen": senior_citizen,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
        }

        try:
            prediction = predict_single_customer(model, customer_record, metadata)
        except ValueError as err:
            st.error(f"Input validation failed: {err}")
            return
        except Exception:
            logger.exception("Unexpected error during single customer inference.")
            st.error("Unable to score this customer profile right now. Please check your inputs.")
            return

        churn_prob = prediction["churn_probability"]
        pred_label = prediction["predicted_label"]
        risk_tier = assign_risk_segment([churn_prob], low_threshold=0.30, high_threshold=0.60)[0]
        single_df = pd.DataFrame([customer_record], columns=ALL_FEATURE_COLUMNS)

        _render_prediction_outcome(
            model=model,
            single_df=single_df,
            pred_label=pred_label,
            churn_prob=churn_prob,
            risk_tier=risk_tier,
            actual_label=None,
        )
