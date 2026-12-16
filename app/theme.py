"""Centralized Noir + Cobalt Blue visual theme and reusable UI components."""

import html
from typing import Dict, Optional, Sequence
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.inference import format_file_size


# Noir + Cobalt Blue color palette (cobalt/sapphire blue accents on dark charcoal/graphite)
NOIR_THEME: Dict[str, str] = {
    "bg_primary": "#0C0D11",
    "bg_surface": "#14161D",
    "bg_elevated": "#1B1E27",
    "border_subtle": "#292D3A",
    "border_accent": "rgba(59, 130, 246, 0.42)",
    "accent_primary": "#3B82F6",
    "accent_button": "#2563EB",
    "accent_button_hover": "#1D4ED8",
    "accent_soft": "#93C5FD",
    "button_text": "#FFFFFF",
    "disabled_bg": "#192030",
    "disabled_border": "#33415C",
    "disabled_text": "#B8CBE8",
    # Backwards-compatible aliases
    "border_gold": "rgba(59, 130, 246, 0.42)",
    "gold_primary": "#3B82F6",
    "gold_hover": "#1D4ED8",
    "champagne": "#93C5FD",
    "button_text_dark": "#FFFFFF",
    "text_primary": "#F4F1EA",
    "text_secondary": "#A1A7B3",
    "risk_high": "#D16666",
    "risk_high_bg": "rgba(209, 102, 102, 0.14)",
    "risk_medium": "#D49A42",
    "risk_medium_bg": "rgba(212, 154, 66, 0.14)",
    "risk_low": "#52A378",
    "risk_low_bg": "rgba(82, 163, 120, 0.14)",
}


def inject_noir_gold_css() -> None:
    """Inject centralized Noir + Cobalt Blue styling across the Streamlit workspace."""
    t = NOIR_THEME
    st.markdown(
        f"""
        <style>
        /* App background & typography */
        .stApp {{
            background-color: {t["bg_primary"]};
            color: {t["text_primary"]};
        }}
        .block-container {{
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
        }}
        h1, h2, h3, h4 {{
            color: {t["text_primary"]};
            letter-spacing: -0.01em;
        }}
        .stCaption, .stCaption p, [data-testid="stCaptionContainer"] p {{
            color: {t["text_secondary"]} !important;
        }}
        [data-testid="stWidgetLabel"] p, [data-testid="stWidgetLabel"] label {{
            color: {t["champagne"]};
            font-weight: 500;
        }}

        /* Sidebar surface & highlighted active navigation item */
        section[data-testid="stSidebar"] {{
            background-color: {t["bg_surface"]};
            border-right: 1px solid {t["border_subtle"]};
        }}
        section[data-testid="stSidebar"] h1,
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] strong {{
            color: {t["champagne"]};
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] {{
            gap: 0.25rem;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label {{
            border-radius: 8px;
            padding: 0.42rem 0.65rem;
            border-left: 2px solid transparent;
            transition: background-color 0.15s ease, border-color 0.15s ease;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {{
            background-color: {t["bg_elevated"]};
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {{
            background-color: {t["bg_elevated"]};
            border-left: 3px solid {t["gold_primary"]};
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {{
            color: {t["champagne"]} !important;
            font-weight: 600 !important;
        }}

        /* Metric cards (clean alignment & restrained height) */
        div[data-testid="stMetric"] {{
            background-color: {t["bg_surface"]};
            border: 1px solid {t["border_subtle"]};
            border-top: 2px solid {t["border_gold"]};
            border-radius: 10px;
            padding: 0.8rem 0.95rem;
            min-height: 112px;
        }}
        div[data-testid="stMetricLabel"] p {{
            color: {t["text_secondary"]} !important;
            font-size: 0.82rem;
            font-weight: 500;
        }}
        div[data-testid="stMetricValue"] {{
            color: {t["text_primary"]} !important;
        }}

        /* Noir + Cobalt Blue drag-and-drop uploader */
        [data-testid="stFileUploaderDropzone"] {{
            background-color: {t["bg_surface"]};
            border: 1.5px dashed {t["border_accent"]};
            border-radius: 12px;
            padding: 1.4rem 1.25rem;
            transition: border-color 0.2s ease, background-color 0.2s ease;
        }}
        [data-testid="stFileUploaderDropzone"]:hover,
        [data-testid="stFileUploaderDropzone"]:focus-within {{
            border-color: {t["accent_primary"]};
            background-color: {t["bg_elevated"]};
        }}

        /* Primary buttons & ALL download buttons in royal cobalt blue with #FFFFFF text */
        .stButton > button[kind="primary"],
        .stDownloadButton button,
        .stDownloadButton > button,
        .stDownloadButton button[kind="primary"],
        .stDownloadButton button[kind="secondary"],
        button[data-testid="stBaseButton-primary"],
        button[data-testid="stBaseButton-primaryFormSubmit"] {{
            background-color: {t["accent_button"]} !important;
            color: {t["button_text"]} !important;
            border: 1px solid {t["accent_primary"]} !important;
            font-weight: 700 !important;
            font-size: 0.94rem !important;
            line-height: 1.3 !important;
            border-radius: 8px;
            display: inline-flex !important;
            align-items: center !important;
            justify-content: center !important;
            text-align: center !important;
        }}
        .stButton > button[kind="primary"] *,
        .stDownloadButton button *,
        .stDownloadButton > button *,
        .stDownloadButton button[kind="primary"] *,
        .stDownloadButton button[kind="secondary"] *,
        button[data-testid="stBaseButton-primary"] *,
        button[data-testid="stBaseButton-primaryFormSubmit"] * {{
            color: {t["button_text"]} !important;
            font-weight: 700 !important;
            font-size: 0.94rem !important;
            line-height: 1.3 !important;
        }}
        .stButton > button[kind="primary"]:hover,
        .stDownloadButton button:hover,
        .stDownloadButton > button:hover,
        .stDownloadButton button[kind="primary"]:hover,
        .stDownloadButton button[kind="secondary"]:hover,
        button[data-testid="stBaseButton-primary"]:hover,
        button[data-testid="stBaseButton-primaryFormSubmit"]:hover {{
            background-color: {t["accent_button_hover"]} !important;
            border-color: {t["accent_soft"]} !important;
            color: {t["button_text"]} !important;
        }}
        .stButton > button[kind="primary"]:hover *,
        .stDownloadButton button:hover *,
        .stDownloadButton > button:hover *,
        button[data-testid="stBaseButton-primary"]:hover *,
        button[data-testid="stBaseButton-primaryFormSubmit"]:hover * {{
            color: {t["button_text"]} !important;
        }}
        .stButton > button:not([kind="primary"]),
        button[data-testid="stBaseButton-secondary"]:not(.stDownloadButton button) {{
            background-color: {t["bg_elevated"]} !important;
            color: {t["accent_soft"]} !important;
            border: 1px solid {t["border_accent"]} !important;
            border-radius: 8px;
            font-size: 0.92rem !important;
            font-weight: 600 !important;
        }}
        .stButton > button:not([kind="primary"]) *,
        button[data-testid="stBaseButton-secondary"]:not(.stDownloadButton button) * {{
            color: {t["accent_soft"]} !important;
            font-weight: 600 !important;
        }}
        .stButton > button:not([kind="primary"]):hover,
        button[data-testid="stBaseButton-secondary"]:not(.stDownloadButton button):hover {{
            border-color: {t["accent_primary"]} !important;
            background-color: #1F2637 !important;
            color: {t["text_primary"]} !important;
        }}
        /* Dropzone upload action sits in blue after secondary rules; specificity beats :not(.stDownloadButton button) cleanly */
        body [data-testid="stFileUploaderDropzone"] button,
        body [data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"] {{
            background-color: {t["accent_button"]} !important;
            color: {t["button_text"]} !important;
            border: 1px solid {t["accent_primary"]} !important;
            font-weight: 700 !important;
            font-size: 0.94rem !important;
            border-radius: 8px !important;
            padding: 0.45rem 1.05rem !important;
        }}
        body [data-testid="stFileUploaderDropzone"] button *,
        body [data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"] * {{
            background-color: transparent !important;
            color: {t["button_text"]} !important;
            border: none !important;
            font-weight: 700 !important;
            font-size: 0.94rem !important;
        }}
        body [data-testid="stFileUploaderDropzone"] button:hover,
        body [data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"]:hover {{
            background-color: {t["accent_button_hover"]} !important;
            border-color: {t["accent_soft"]} !important;
            color: {t["button_text"]} !important;
        }}
        body [data-testid="stFileUploaderDropzone"] button:hover *,
        body [data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"]:hover * {{
            background-color: transparent !important;
            color: {t["button_text"]} !important;
        }}
        /* Accessible disabled state: clearly distinct from active blue while keeping text readable */
        .stDownloadButton button:disabled,
        .stDownloadButton button[disabled],
        .stDownloadButton > button:disabled,
        .stDownloadButton > button[disabled],
        .stButton > button:disabled,
        .stButton > button[disabled],
        button[data-testid="stBaseButton-primary"]:disabled,
        button[data-testid="stBaseButton-secondary"]:disabled {{
            background-color: {t["disabled_bg"]} !important;
            border: 1px solid {t["disabled_border"]} !important;
            color: {t["disabled_text"]} !important;
            opacity: 0.92 !important;
            cursor: not-allowed !important;
        }}
        .stDownloadButton button:disabled *,
        .stDownloadButton button[disabled] *,
        .stDownloadButton > button:disabled *,
        .stDownloadButton > button[disabled] *,
        .stButton > button:disabled *,
        .stButton > button[disabled] * {{
            color: {t["disabled_text"]} !important;
            background-color: transparent !important;
        }}
        .stButton > button:focus-visible,
        .stDownloadButton button:focus-visible,
        .stDownloadButton > button:focus-visible,
        input:focus-visible {{
            outline: 2px solid {t["accent_soft"]} !important;
            outline-offset: 2px;
        }}

        @media (max-width: 960px) {{
            div[data-testid="stHorizontalBlock"] {{
                flex-wrap: wrap !important;
                gap: 0.75rem !important;
            }}
            div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {{
                min-width: 175px !important;
                flex: 1 1 175px !important;
            }}
        }}

        /* Inputs, selects & containers */
        div[data-baseweb="input"] > div,
        div[data-baseweb="select"] > div {{
            background-color: {t["bg_surface"]};
            border-color: {t["border_subtle"]};
        }}
        div[data-baseweb="input"] > div:focus-within,
        div[data-baseweb="select"] > div:focus-within {{
            border-color: {t["gold_primary"]};
        }}

        /* Custom Noir + Cobalt Blue workspace components (minimal & uncluttered) */
        .noir-header {{
            background-color: {t["bg_surface"]};
            border: 1px solid {t["border_subtle"]};
            border-left: 3px solid {t["gold_primary"]};
            border-radius: 10px;
            padding: 0.9rem 1.2rem;
            margin-bottom: 0.9rem;
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 0.75rem;
        }}
        .noir-header-eyebrow {{
            color: {t["gold_primary"]};
            font-size: 0.7rem;
            font-weight: 600;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            margin-bottom: 0.15rem;
        }}
        .noir-header-title {{
            color: {t["text_primary"]};
            font-size: 1.45rem;
            font-weight: 700;
            margin: 0;
            line-height: 1.2;
        }}
        .noir-header-desc {{
            color: {t["text_secondary"]};
            font-size: 0.9rem;
            margin: 0.2rem 0 0 0;
        }}
        .noir-sidebar-card {{
            background-color: {t["bg_elevated"]};
            border: 1px solid {t["border_subtle"]};
            border-radius: 8px;
            padding: 0.65rem 0.75rem;
            margin-bottom: 0.6rem;
        }}
        .noir-sidebar-label {{
            color: {t["text_secondary"]};
            font-size: 0.7rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
        }}
        .noir-sidebar-val {{
            color: {t["text_primary"]};
            font-size: 0.86rem;
            font-weight: 600;
            word-break: break-word;
            margin-bottom: 0.25rem;
        }}
        .noir-stepper {{
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.65rem;
            margin: 0.5rem 0 1rem 0;
        }}
        .noir-step {{
            background-color: {t["bg_surface"]};
            border: 1px solid {t["border_subtle"]};
            border-radius: 8px;
            padding: 0.55rem 0.75rem;
            font-size: 0.84rem;
            color: {t["text_secondary"]};
        }}
        .noir-step-active {{
            background-color: {t["bg_elevated"]};
            border: 1px solid {t["gold_primary"]};
            color: {t["champagne"]};
            font-weight: 600;
        }}
        .noir-step-done {{
            background-color: {t["bg_surface"]};
            border: 1px solid rgba(82, 163, 120, 0.45);
            color: {t["risk_low"]};
            font-weight: 600;
        }}
        .noir-status-pill {{
            background-color: {t["bg_elevated"]};
            border: 1px solid {t["border_gold"]};
            border-radius: 999px;
            padding: 0.4rem 0.85rem;
            font-size: 0.82rem;
            color: {t["champagne"]};
            white-space: nowrap;
        }}
        .noir-status-dot-ok {{
            color: {t["risk_low"]};
            margin-right: 0.35rem;
        }}
        .noir-status-dot-err {{
            color: {t["risk_high"]};
            margin-right: 0.35rem;
        }}
        .noir-section-head {{
            border-bottom: 1px solid {t["border_subtle"]};
            padding-bottom: 0.4rem;
            margin: 1.2rem 0 0.75rem 0;
        }}
        .noir-section-head h3 {{
            color: {t["champagne"]};
            font-size: 1.1rem;
            font-weight: 600;
            margin: 0;
        }}
        .noir-section-sub {{
            color: {t["text_secondary"]};
            font-size: 0.84rem;
            margin: 0.2rem 0 0 0;
        }}
        .noir-meta-strip {{
            background-color: {t["bg_surface"]};
            border: 1px solid {t["border_subtle"]};
            border-radius: 10px;
            padding: 0.8rem 1rem;
            margin: 0.65rem 0 1rem 0;
            display: flex;
            flex-wrap: wrap;
            gap: 1.5rem;
            align-items: center;
        }}
        .noir-meta-item {{
            display: flex;
            flex-direction: column;
        }}
        .noir-meta-label {{
            color: {t["text_secondary"]};
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
        }}
        .noir-meta-val {{
            color: {t["text_primary"]};
            font-size: 0.95rem;
            font-weight: 600;
        }}
        .noir-badge-ok {{
            color: {t["risk_low"]};
            background: {t["risk_low_bg"]};
            border: 1px solid rgba(82, 163, 120, 0.35);
            border-radius: 6px;
            padding: 0.2rem 0.55rem;
            font-size: 0.82rem;
            font-weight: 600;
        }}
        .noir-badge-warn {{
            color: {t["risk_medium"]};
            background: {t["risk_medium_bg"]};
            border: 1px solid rgba(212, 154, 66, 0.35);
            border-radius: 6px;
            padding: 0.2rem 0.55rem;
            font-size: 0.82rem;
            font-weight: 600;
        }}
        .noir-badge-err {{
            color: {t["risk_high"]};
            background: {t["risk_high_bg"]};
            border: 1px solid rgba(209, 102, 102, 0.35);
            border-radius: 6px;
            padding: 0.2rem 0.55rem;
            font-size: 0.82rem;
            font-weight: 600;
        }}
        .noir-empty-panel {{
            background-color: {t["bg_surface"]};
            border: 1px solid {t["border_subtle"]};
            border-radius: 10px;
            padding: 1.5rem;
            text-align: center;
            color: {t["text_secondary"]};
            margin: 0.5rem 0;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_workspace_header(
    title: str,
    description: str,
    status_text: str,
    eyebrow: str = "",
    status_ok: bool = True,
) -> None:
    """Render a clean workspace header with active context indicator."""
    dot_cls = "noir-status-dot-ok" if status_ok else "noir-status-dot-err"
    safe_title = html.escape(title)
    safe_desc = html.escape(description)
    safe_status = html.escape(status_text)
    eyebrow_html = (
        f'<div class="noir-header-eyebrow">{html.escape(eyebrow)}</div>'
        if eyebrow
        else ""
    )

    header_html = (
        '<div class="noir-header">'
        f'<div>{eyebrow_html}<h1 class="noir-header-title">{safe_title}</h1>'
        f'<p class="noir-header-desc">{safe_desc}</p></div>'
        f'<div class="noir-status-pill"><span class="{dot_cls}">●</span>{safe_status}</div>'
        "</div>"
    )
    st.markdown(header_html, unsafe_allow_html=True)


def render_onboarding_stepper(current_step: int) -> None:
    """Render a clear three-stage upload workflow indicator."""
    steps = [
        (1, "1. Upload CSV"),
        (2, "2. Validate & Preview"),
        (3, "3. Confirm & Process"),
    ]
    blocks = []
    for num, label in steps:
        if num < current_step:
            cls = "noir-step noir-step-done"
            prefix = "✓ "
        elif num == current_step:
            cls = "noir-step noir-step-active"
            prefix = ""
        else:
            cls = "noir-step"
            prefix = ""
        blocks.append(f'<div class="{cls}">{prefix}{html.escape(label)}</div>')
    st.markdown(f'<div class="noir-stepper">{"".join(blocks)}</div>', unsafe_allow_html=True)


def render_section_header(title: str, subtitle: str = "") -> None:
    """Render a restrained Noir + Cobalt Blue section divider header."""
    safe_title = html.escape(title)
    sub_html = f'<p class="noir-section-sub">{html.escape(subtitle)}</p>' if subtitle else ""
    st.markdown(
        f'<div class="noir-section-head"><h3>{safe_title}</h3>{sub_html}</div>',
        unsafe_allow_html=True,
    )


def render_upload_metadata_strip(
    filename: str,
    row_count: int,
    col_count: int,
    status_label: str,
    status_level: str = "ok",
    file_size_bytes: Optional[int] = None,
) -> None:
    """Display uploaded CSV filename, actual file size, data row count, and validation status."""
    badge_cls = {
        "ok": "noir-badge-ok",
        "warn": "noir-badge-warn",
        "err": "noir-badge-err",
    }.get(status_level, "noir-badge-ok")

    size_item = (
        f'<div class="noir-meta-item">'
        f'<span class="noir-meta-label">File Size</span>'
        f'<span class="noir-meta-val">{html.escape(format_file_size(file_size_bytes))}</span>'
        f"</div>"
        if file_size_bytes is not None
        else ""
    )

    strip_html = (
        '<div class="noir-meta-strip">'
        f'<div class="noir-meta-item"><span class="noir-meta-label">Uploaded File</span><span class="noir-meta-val">{html.escape(filename)}</span></div>'
        f"{size_item}"
        f'<div class="noir-meta-item"><span class="noir-meta-label">Data Records</span><span class="noir-meta-val">{row_count:,}</span></div>'
        f'<div class="noir-meta-item"><span class="noir-meta-label">Columns</span><span class="noir-meta-val">{col_count}</span></div>'
        f'<div class="noir-meta-item"><span class="noir-meta-label">Validation Status</span><span class="{badge_cls}">{html.escape(status_label)}</span></div>'
        "</div>"
    )
    st.markdown(strip_html, unsafe_allow_html=True)


def style_prediction_results_table(display_df: pd.DataFrame):
    """Apply Noir + Cobalt Blue risk indicator colors and numeric formatting to results table."""
    t = NOIR_THEME

    def _risk_cell_style(val: object) -> str:
        text = str(val)
        if "High Risk" in text:
            return f"color: {t['risk_high']}; background-color: {t['risk_high_bg']}; font-weight: 600;"
        if "Medium Risk" in text:
            return f"color: {t['risk_medium']}; background-color: {t['risk_medium_bg']}; font-weight: 600;"
        if "Low Risk" in text:
            return f"color: {t['risk_low']}; background-color: {t['risk_low_bg']}; font-weight: 600;"
        return ""

    def _churn_cell_style(val: object) -> str:
        if val == "Yes":
            return f"color: {t['risk_high']}; font-weight: 600;"
        if val == "No":
            return f"color: {t['risk_low']}; font-weight: 600;"
        return ""

    styler = display_df.style
    if "Risk_Category" in display_df.columns:
        styler = styler.map(_risk_cell_style, subset=["Risk_Category"])
    if "Predicted_Churn" in display_df.columns:
        styler = styler.map(_churn_cell_style, subset=["Predicted_Churn"])

    fmt_map = {}
    if "Churn_Probability" in display_df.columns:
        fmt_map["Churn_Probability"] = "{:.2%}"
    if "MonthlyCharges" in display_df.columns:
        fmt_map["MonthlyCharges"] = "${:,.2f}"
    if "tenure" in display_df.columns:
        fmt_map["tenure"] = "{:.0f} mo"
    if fmt_map:
        styler = styler.format(fmt_map)

    return styler


def render_active_dataset_banner(bundle: dict) -> None:
    """Render a clean, lightweight active-dataset summary bar without technical clutter."""
    name = str(bundle.get("dataset_name", "Unknown"))
    valid_rows = int(bundle.get("valid_rows", 0))
    total_rows = int(bundle.get("total_uploaded_rows", valid_rows))
    rows_label = (
        f"{valid_rows:,} customers"
        if valid_rows == total_rows
        else f"{valid_rows:,} valid / {total_rows:,} uploaded"
    )
    label_badge = (
        '<span class="noir-badge-ok">Actual Churn Labels: Included</span>'
        if bundle.get("has_actual_labels")
        else '<span class="noir-badge-warn">Actual Churn Labels: Not Included</span>'
    )
    banner_html = (
        '<div class="noir-meta-strip">'
        f'<div class="noir-meta-item"><span class="noir-meta-label">Active Dataset</span><span class="noir-meta-val">{html.escape(name)}</span></div>'
        f'<div class="noir-meta-item"><span class="noir-meta-label">Customer Records</span><span class="noir-meta-val">{html.escape(rows_label)}</span></div>'
        f'<div class="noir-meta-item"><span class="noir-meta-label">Ground Truth</span>{label_badge}</div>'
        "</div>"
    )
    st.markdown(banner_html, unsafe_allow_html=True)


def build_binned_distribution_figure(
    df: pd.DataFrame,
    value_col: str,
    group_col: str,
    color_map: Dict[str, str],
    category_order: Sequence[str],
    nbins: int,
    title: str,
    xaxis_title: str,
    yaxis_title: str,
    histnorm: str = "count",
    barmode: str = "overlay",
    opacity: float = 0.72,
) -> go.Figure:
    """Build a lightweight exact histogram over up to 250,000 rows using NumPy binning."""
    vals = pd.to_numeric(df[value_col], errors="coerce").dropna().to_numpy(dtype=float)
    fig = go.Figure()
    if vals.size == 0:
        fig.update_layout(title=title, xaxis_title=xaxis_title, yaxis_title=yaxis_title)
        return fig

    v_min, v_max = float(vals.min()), float(vals.max())
    if np.isclose(v_min, v_max):
        v_min -= 0.5
        v_max += 0.5
    edges = np.linspace(v_min, v_max, max(2, int(nbins)) + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    width = float(edges[1] - edges[0]) * (0.9 if barmode == "stack" else 0.94)
    use_density = histnorm == "probability density"

    present_groups = [g for g in category_order if g in set(df[group_col].astype(str).unique())]
    for grp in present_groups:
        grp_vals = pd.to_numeric(
            df.loc[df[group_col].astype(str) == grp, value_col], errors="coerce"
        ).dropna().to_numpy(dtype=float)
        if grp_vals.size == 0:
            continue
        heights, _ = np.histogram(grp_vals, bins=edges, density=use_density)
        fig.add_trace(
            go.Bar(
                x=centers,
                y=heights,
                width=width,
                name=grp,
                marker_color=color_map.get(grp, NOIR_THEME["accent_primary"]),
                opacity=opacity,
            )
        )

    fig.update_layout(
        title=title,
        xaxis_title=xaxis_title,
        yaxis_title=yaxis_title,
        barmode=barmode,
        legend_title=group_col,
    )
    return fig
