"""Streamlined three-stage CSV dataset upload, validation, and confirmation view."""

import gc
import hashlib
import logging
from typing import Any, Dict, Optional
import pandas as pd
import streamlit as st

logger = logging.getLogger("churn_analytics")

from app.theme import (
    NOIR_THEME,
    render_onboarding_stepper,
    render_upload_metadata_strip,
    render_workspace_header,
)
from src.batch_analytics import filter_dataframe_by_search, paginate_dataframe
from src.dataset_manager import compute_dataframe_signature, process_dataset_bundle
from src.inference import (
    ALL_FEATURE_COLUMNS,
    DEFAULT_INFERENCE_CHUNK_SIZE,
    MAX_BATCH_ROWS,
    MAX_UPLOAD_SIZE_BYTES,
    format_file_size,
    get_uploaded_file_size_bytes,
    validate_and_prepare_batch_df,
    validate_uploaded_csv_file,
)


def _step_onboarding_page(delta: int, total_pages: int) -> None:
    """Move preview page cursor safely within bounds."""
    cur = int(st.session_state.get("onboarding_preview_page", 1))
    st.session_state["onboarding_preview_page"] = min(max(1, cur + delta), max(1, total_pages))


def render_dataset_onboarding(
    model: Any,
    metadata: Dict[str, Any],
    default_cleaned_df: pd.DataFrame,
    active_bundle: Optional[Dict[str, Any]],
    on_activate_bundle,
    on_load_default,
    on_cancel_replace=None,
) -> None:
    """Render a clear three-stage CSV upload, validation preview, and confirm flow."""
    render_workspace_header(
        title="Upload Customer Dataset",
        description="Upload a CSV file once to update churn insights and predictions across all sections.",
        status_text=f"Max {MAX_UPLOAD_SIZE_BYTES // (1024 * 1024)} MB · {MAX_BATCH_ROWS:,} records",
        status_ok=model is not None,
    )

    # Top return control when replacing an active dataset
    action_cols = st.columns([1.3, 1.5, 2.2])
    with action_cols[0]:
        if active_bundle is not None and on_cancel_replace is not None:
            if st.button(
                "← Back to Dashboard",
                key="onboarding_return_btn",
                width="stretch",
            ):
                on_cancel_replace()
                st.rerun()
    with action_cols[1]:
        if active_bundle is not None and active_bundle.get("source_type") == "custom":
            if st.button(
                "Load Default Dataset (7,043 rows)",
                key="onboarding_load_default_btn",
                width="stretch",
                help="Switch back to the built-in cleaned Telco dataset",
            ):
                on_load_default()
                st.rerun()

    # Determine initial stage (1 = Upload, 2 = Validate & Preview, 3 = Confirm)
    max_mb = MAX_UPLOAD_SIZE_BYTES // (1024 * 1024)
    up_left, up_right = st.columns([2.3, 1.0])

    with up_left:
        uploaded_file = st.file_uploader(
            "Drag and drop a UTF-8 CSV file, or click Browse files",
            type=["csv"],
            key="central_dataset_uploader",
            help=(
                f"Supported format: UTF-8 CSV · Maximum file size: {max_mb} MB · "
                f"Maximum records: {MAX_BATCH_ROWS:,}. Must include the 19 required customer features."
            ),
        )

    with up_right:
        st.markdown("**Upload Requirements**")
        st.caption(
            f"• Format: UTF-8 CSV\n"
            f"• Maximum file size: **{max_mb} MB**\n"
            f"• Maximum records: **{MAX_BATCH_ROWS:,}**\n"
            "• Includes the 19 customer features (`customerID` & `Churn` optional)"
        )
        sample_template = default_cleaned_df[ALL_FEATURE_COLUMNS].head(10).copy()
        sample_template.insert(
            0, "customerID", [f"SAMPLE-{i:04d}" for i in range(1, len(sample_template) + 1)]
        )
        st.download_button(
            label="Download CSV Template",
            data=sample_template.to_csv(index=False).encode("utf-8"),
            file_name="telco_churn_template.csv",
            mime="text/csv",
            type="primary",
            key="onboarding_download_template_btn",
            width="stretch",
            help="Download a small formatted CSV example showing required columns",
        )

    if uploaded_file is None:
        render_onboarding_stepper(1)
        st.info("Select a CSV file above to validate your records and preview the dataset before processing.")
        return

    file_name = getattr(uploaded_file, "name", "uploaded.csv")
    file_size_bytes = get_uploaded_file_size_bytes(uploaded_file)

    # Stage 2: Parse & validate file size / row bounds / schema cleanly
    try:
        uploaded_df = validate_uploaded_csv_file(uploaded_file)
    except ValueError as err:
        render_onboarding_stepper(2)
        render_upload_metadata_strip(
            filename=file_name,
            row_count=0,
            col_count=0,
            status_label="Validation Failed",
            status_level="err",
            file_size_bytes=file_size_bytes,
        )
        st.error(f"Could not accept this file: {err}")
        return
    except Exception:
        render_onboarding_stepper(2)
        st.error("Unable to read this file. Please ensure it is a valid UTF-8 encoded CSV.")
        return

    file_bytes = uploaded_file.getvalue() if hasattr(uploaded_file, "getvalue") else b""
    file_hash = hashlib.sha256(file_bytes).hexdigest()

    try:
        valid_df, invalid_df, warnings = validate_and_prepare_batch_df(uploaded_df)
    except ValueError as err:
        render_onboarding_stepper(2)
        render_upload_metadata_strip(
            filename=file_name,
            row_count=len(uploaded_df),
            col_count=len(uploaded_df.columns),
            status_label="Missing or Invalid Columns",
            status_level="err",
            file_size_bytes=file_size_bytes,
        )
        st.error(f"Schema check failed: {err}")
        return

    valid_count = len(valid_df)
    invalid_count = len(invalid_df)

    if valid_count == 0:
        render_onboarding_stepper(2)
        render_upload_metadata_strip(
            filename=file_name,
            row_count=len(uploaded_df),
            col_count=len(uploaded_df.columns),
            status_label=f"0 Valid · {invalid_count:,} Invalid",
            status_level="err",
            file_size_bytes=file_size_bytes,
        )
        st.error("No valid customer records were found in this CSV. Expand the error table below to review issues.")
        if not invalid_df.empty:
            with st.expander("View skipped row details", expanded=True):
                st.dataframe(invalid_df, width="stretch", hide_index=True)
        return

    render_onboarding_stepper(3)

    if invalid_count > 0:
        status_label = f"Ready · {valid_count:,} Valid ({invalid_count:,} Skipped)"
        status_level = "warn"
    else:
        status_label = f"Validated · {valid_count:,} Ready"
        status_level = "ok"

    render_upload_metadata_strip(
        filename=file_name,
        row_count=len(uploaded_df),
        col_count=len(uploaded_df.columns),
        status_label=status_label,
        status_level=status_level,
        file_size_bytes=file_size_bytes,
    )

    if invalid_count > 0:
        st.warning(
            f"{valid_count:,} valid customer records are ready to process. "
            f"{invalid_count:,} row(s) had invalid values and will be skipped."
        )
        with st.expander(f"Review skipped rows ({invalid_count:,})", expanded=False):
            st.dataframe(invalid_df, width="stretch", hide_index=True)
    else:
        st.success(
            f"Validation passed: **{valid_count:,} records** ({format_file_size(file_size_bytes)}) ready to score."
        )

    # Collapse optional technical notes cleanly so valid uploads remain calm
    if warnings:
        with st.expander(f"Data notes ({len(warnings)})", expanded=False):
            for msg in warnings:
                st.caption(f"• {msg}")

    # Compact Preview
    with st.expander("Preview uploaded records", expanded=True):
        prev_search = st.text_input(
            "Filter preview",
            placeholder="Search by customerID, contract, or payment method...",
            key="onboarding_preview_search",
        )
        searched_df = filter_dataframe_by_search(valid_df, prev_search)
        page_num = int(st.session_state.get("onboarding_preview_page", 1))
        page_slice, page_info = paginate_dataframe(searched_df, page=page_num, page_size=10)
        st.session_state["onboarding_preview_page"] = page_info["page"]

        c_info, c_prev, c_lbl, c_next = st.columns([2.8, 0.7, 1.0, 0.7])
        with c_info:
            st.caption(
                f"Showing **{page_info['start_row']:,}–{page_info['end_row']:,}** of "
                f"**{page_info['total_rows']:,}** valid records · **{len(valid_df.columns)}** columns"
            )
        with c_prev:
            st.button(
                "Prev",
                key="onboarding_prev_btn",
                disabled=page_info["page"] <= 1,
                on_click=_step_onboarding_page,
                args=(-1, page_info["total_pages"]),
                width="stretch",
            )
        with c_lbl:
            st.markdown(
                f"<div style='text-align:center; padding-top:0.45rem; color:{NOIR_THEME['accent_soft']}; font-size:0.84rem;'>"
                f"Page {page_info['page']} / {page_info['total_pages']}</div>",
                unsafe_allow_html=True,
            )
        with c_next:
            st.button(
                "Next",
                key="onboarding_next_btn",
                disabled=page_info["page"] >= page_info["total_pages"],
                on_click=_step_onboarding_page,
                args=(1, page_info["total_pages"]),
                width="stretch",
            )
        st.dataframe(page_slice, width="stretch", hide_index=True)

    # Stage 3: Confirm & Process Dataset
    st.markdown("<div style='height:0.35rem;'></div>", unsafe_allow_html=True)
    if st.button(
        f"Confirm and Process Dataset ({valid_count:,} records)",
        type="primary",
        key="onboarding_confirm_process_btn",
        width="stretch",
        help="Run predictions once and update all five analytics views",
    ):
        with st.spinner(f"Scoring {valid_count:,} customer records..."):
            try:
                bundle_cache = st.session_state.setdefault("dataset_bundle_cache", {})
                dataset_key = f"custom:{file_name}:{file_hash or compute_dataframe_signature(uploaded_df, file_name)}"
                if dataset_key not in bundle_cache:
                    bundle_cache.clear()
                    gc.collect()
                    bundle_cache[dataset_key] = process_dataset_bundle(
                        model=model,
                        raw_df=uploaded_df,
                        dataset_name=file_name,
                        source_type="custom",
                        metadata=metadata,
                        dataset_key=dataset_key,
                        file_size_bytes=file_size_bytes,
                        chunk_size=DEFAULT_INFERENCE_CHUNK_SIZE,
                    )
                on_activate_bundle(bundle_cache[dataset_key])
            except ValueError as err:
                gc.collect()
                logger.warning("Dataset validation error on %s: %s", file_name, err)
                st.error(f"Could not process this dataset: {err}")
                return
            except Exception:
                gc.collect()
                logger.exception("Unexpected dataset processing failure for %s", file_name)
                st.error(
                    "An unexpected error occurred while processing this dataset. "
                    "Please check the file format or try a smaller batch."
                )
                return
        st.rerun()
