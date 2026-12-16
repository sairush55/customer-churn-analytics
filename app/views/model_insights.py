"""Model Insights view separating plain-English holdout summary from collapsed technical details."""

from typing import Any, Dict, Optional
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.theme import (
    NOIR_THEME,
    build_binned_distribution_figure,
    render_active_dataset_banner,
    render_workspace_header,
)


def render_model_insights(
    metadata: Dict[str, Any],
    comparison_df: pd.DataFrame,
    xgb_importance_df: pd.DataFrame,
    perm_importance_df: pd.DataFrame,
    holdout_roc: Optional[Dict[str, Any]] = None,
    active_bundle: Optional[Dict[str, Any]] = None,
) -> None:
    """Render concise holdout evaluation metrics upfront and technical diagnostics in expanders."""
    best_name = metadata.get("best_model_name", "Selected Model") if metadata else "Unavailable"

    render_workspace_header(
        title="Model Insights",
        description="Verified holdout performance for the active churn prediction model.",
        status_text=f"Selected Model · {best_name}",
        status_ok=bool(metadata),
    )

    if not metadata or comparison_df is None or comparison_df.empty:
        st.error("Model evaluation artifacts are missing or unavailable.")
        return

    metrics = metadata.get("test_metrics", {})
    test_rows = int(metadata.get("split_config", {}).get("test_rows", 1409))

    st.info(
        f"**Selected Model: {best_name}** — Evaluated once on a held-out benchmark of **{test_rows:,} Telco customers** "
        "to maximize early detection of likely churners without retraining on uploaded files."
    )

    # 1. Business-friendly top holdout metrics with plain-English tooltips
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric(
        "Accuracy",
        f"{metrics.get('accuracy', 0.0):.4f}",
        help="Share of all test predictions (both churn and retained) that matched actual outcomes.",
    )
    m2.metric(
        "Precision",
        f"{metrics.get('precision', 0.0):.4f}",
        help="Of customers flagged as likely to churn, the share that actually churned.",
    )
    m3.metric(
        "Recall",
        f"{metrics.get('recall', 0.0):.4f}",
        help="Of all customers who actually churned, the share successfully caught by the model (primary priority).",
    )
    m4.metric(
        "F1-Score",
        f"{metrics.get('f1_score', 0.0):.4f}",
        help="Balanced summary combining Precision and Recall into a single score.",
    )
    m5.metric(
        "ROC-AUC",
        f"{metrics.get('roc_auc', 0.0):.4f}",
        help="Measures how reliably the model ranks higher-risk customers above lower-risk customers (1.0 is perfect).",
    )
    st.caption(
        f"Hover over any metric above for a plain-English definition. Holdout metrics remain fixed to the original "
        f"{test_rows:,}-customer test split and never change when new CSVs are uploaded."
    )

    # 2. Technical Diagnostics inside tidy collapsed expanders
    with st.expander("Confusion Matrix & ROC Curve", expanded=False):
        cm_col, roc_col = st.columns(2)
        with cm_col:
            tn = int(metrics.get("tn", 0))
            fp = int(metrics.get("fp", 0))
            fn = int(metrics.get("fn", 0))
            tp = int(metrics.get("tp", 0))
            cm_matrix = np.array([[tn, fp], [fn, tp]])
            fig_cm = px.imshow(
                cm_matrix,
                x=["Predicted: No (0)", "Predicted: Yes (1)"],
                y=["Actual: No (0)", "Actual: Yes (1)"],
                text_auto=True,
                color_continuous_scale="Blues",
                aspect="auto",
                title=f"Holdout Confusion Matrix ({best_name})",
            )
            fig_cm.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig_cm, width="stretch")

        with roc_col:
            if holdout_roc and "fpr" in holdout_roc and "tpr" in holdout_roc:
                auc_val = holdout_roc.get("roc_auc") or metrics.get("roc_auc", 0.0)
                fig_roc = go.Figure()
                fig_roc.add_trace(
                    go.Scatter(
                        x=holdout_roc["fpr"],
                        y=holdout_roc["tpr"],
                        mode="lines",
                        name=f"{best_name} (AUC = {auc_val:.4f})",
                        line=dict(color=NOIR_THEME["accent_primary"], width=2.5),
                    )
                )
                fig_roc.add_trace(
                    go.Scatter(
                        x=[0, 1],
                        y=[0, 1],
                        mode="lines",
                        name="Random Baseline (AUC = 0.50)",
                        line=dict(color=NOIR_THEME["text_secondary"], width=1.5, dash="dash"),
                    )
                )
                fig_roc.update_layout(
                    title="Holdout Test ROC Curve",
                    xaxis_title="False Positive Rate",
                    yaxis_title="True Positive Rate (Recall)",
                    xaxis_range=[0, 1],
                    yaxis_range=[0, 1.02],
                    legend=dict(yanchor="bottom", y=0.04, xanchor="right", x=0.98),
                )
                st.plotly_chart(fig_roc, width="stretch")
            else:
                st.info("ROC curve points were not supplied.")

    with st.expander("Feature Importance & Key Drivers", expanded=False):
        exp_left, exp_right = st.columns(2)
        with exp_left:
            if xgb_importance_df is None or xgb_importance_df.empty:
                st.warning("Gain feature importance data is unavailable.")
            else:
                plot_xgb = xgb_importance_df.sort_values("importance_pct", ascending=True)
                fig_xgb = px.bar(
                    plot_xgb,
                    x="importance_pct",
                    y="feature",
                    orientation="h",
                    text=plot_xgb["importance_pct"].map(lambda v: f"{v:.1f}%"),
                    title="Top Encoded Attributes (Gain Share %)",
                )
                fig_xgb.update_traces(textposition="outside", marker_color=NOIR_THEME["accent_primary"])
                fig_xgb.update_layout(
                    xaxis_title="Importance Share (%)",
                    yaxis_title="",
                    xaxis_range=[0, max(plot_xgb["importance_pct"].max(), 1) * 1.22],
                )
                st.plotly_chart(fig_xgb, width="stretch")

        with exp_right:
            if perm_importance_df is None or perm_importance_df.empty:
                st.warning("Permutation importance data is unavailable.")
            else:
                top_perm = perm_importance_df.head(12).sort_values("recall_drop_mean", ascending=True)
                fig_perm = go.Figure(
                    go.Bar(
                        x=top_perm["recall_drop_mean"],
                        y=top_perm["feature"],
                        orientation="h",
                        error_x=dict(type="data", array=top_perm["recall_drop_std"], visible=True),
                        marker_color=NOIR_THEME["risk_high"],
                    )
                )
                fig_perm.update_layout(
                    title="Holdout Recall Impact When Attribute Is Shuffled",
                    xaxis_title="Mean Recall Drop (± std)",
                    yaxis_title="",
                )
                st.plotly_chart(fig_perm, width="stretch")

        st.caption(
            "Feature importance reflects historical correlations learned by the model—not guaranteed causal triggers."
        )

    with st.expander("Model Comparison (6 Evaluated Algorithms)", expanded=False):
        melted = comparison_df.melt(
            id_vars="model_name",
            value_vars=["recall", "precision", "f1_score", "roc_auc", "accuracy"],
            var_name="Metric",
            value_name="Score",
        )
        fig_comp = px.bar(
            melted,
            x="model_name",
            y="Score",
            color="Metric",
            barmode="group",
            title="Holdout Test Scores Across Candidate Models",
        )
        fig_comp.update_layout(xaxis_title="", yaxis_range=[0, 1.05], xaxis_tickangle=-18)
        st.plotly_chart(fig_comp, width="stretch")

        st.dataframe(
            comparison_df.style.format(
                {
                    "accuracy": "{:.4f}",
                    "precision": "{:.4f}",
                    "recall": "{:.4f}",
                    "f1_score": "{:.4f}",
                    "roc_auc": "{:.4f}",
                }
            ),
            width="stretch",
            hide_index=True,
        )

    # 3. Active Dataset Prediction Overview (strictly isolated from authoritative holdout metrics)
    if active_bundle and isinstance(active_bundle.get("results_df"), pd.DataFrame) and not active_bundle["results_df"].empty:
        active_df = active_bundle["results_df"]
        with st.expander(
            f"Active Dataset Prediction Summary — {active_bundle.get('dataset_name', 'Active Dataset')}",
            expanded=False,
        ):
            render_active_dataset_banner(active_bundle)
            pred_yes = int((active_df["Predicted_Churn"] == "Yes").sum())
            pred_no = int((active_df["Predicted_Churn"] == "No").sum())
            avg_prob = float(active_df["Churn_Probability"].mean())

            ac1, ac2, ac3, ac4 = st.columns(4)
            ac1.metric("Records Scored", f"{len(active_df):,}")
            ac2.metric("Predicted Churn", f"{pred_yes:,}", f"{pred_yes / len(active_df):.1%}", delta_color="off")
            ac3.metric("Predicted Retained", f"{pred_no:,}", f"{pred_no / len(active_df):.1%}", delta_color="off")
            ac4.metric("Avg Risk Score", f"{avg_prob:.2%}")

            fig_prob_hist = build_binned_distribution_figure(
                df=active_df,
                value_col="Churn_Probability",
                group_col="Risk_Category",
                color_map={
                    "Low Risk": NOIR_THEME["risk_low"],
                    "Medium Risk": NOIR_THEME["risk_medium"],
                    "High Risk": NOIR_THEME["risk_high"],
                },
                category_order=["Low Risk", "Medium Risk", "High Risk"],
                nbins=25,
                title="Active Dataset Churn Probability Distribution",
                xaxis_title="Predicted Churn Probability",
                yaxis_title="Customers",
                histnorm="count",
                barmode="stack",
                opacity=0.88,
            )
            st.plotly_chart(fig_prob_hist, width="stretch")

            actual_eval = active_bundle.get("actual_eval")
            if active_bundle.get("has_actual_labels") and actual_eval:
                st.markdown("**Active Dataset Evaluation (Compared Against Uploaded `Churn` Labels)**")
                ec1, ec2, ec3, ec4, ec5 = st.columns(5)
                ec1.metric("Accuracy", f"{actual_eval['accuracy']:.4f}")
                ec2.metric("Precision", f"{actual_eval['precision']:.4f}")
                ec3.metric("Recall", f"{actual_eval['recall']:.4f}")
                ec4.metric("F1-Score", f"{actual_eval['f1_score']:.4f}")
                ec5.metric(
                    "ROC-AUC",
                    f"{actual_eval['roc_auc']:.4f}" if actual_eval["roc_auc"] is not None else "N/A",
                )
                st.caption(
                    f"Computed across {actual_eval['evaluated_rows']:,} labeled rows separately from the holdout test split."
                )
            else:
                st.info(
                    "Active dataset accuracy metrics are not shown because this CSV does not contain valid actual `Churn` labels."
                )
