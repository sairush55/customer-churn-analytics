# Phase 4 Final Acceptance & UI/UX Refinement Report

## 1. Executive Summary

Phase 4 UI/UX refinement, 50 MB / 250,000-record scaling, and live browser acceptance testing have been completed on the **Customer Churn Prediction & Analytics Platform**.

- **Main Landing Experience:** Application opens directly on **Business Dashboard** with 4 executive KPIs (`Total Customers`, `Predicted Churners`, `Predicted Churn Rate`, `High-Risk Customers`), `Actual vs. Predicted Churn` (only when genuine labels exist), contract analysis, customer risk distribution, and NumPy-binned billing/tenure visuals.
- **CSV Upload Capacity:** Configured end-to-end at **50 MB** (`server.maxUploadSize = 50`, `MAX_UPLOAD_SIZE_BYTES = 52,428,800`) and **250,000 data records** (excluding header; `MAX_BATCH_ROWS = 250_000`) with controlled chunked scoring (`25,000` rows per batch), memory telemetry (`get_process_memory_mb()`), single-session custom bundle caching, and safe `MemoryError` handling.
- **Zero Model Retraining or Dataset Mutation:** `models/best_churn_model.joblib`, `data/raw/telco_customer_churn.csv`, and `data/processed/cleaned_data.csv` remain completely untouched (verified via SHA-256 checksums).

---

## 2. Before / After Usability Findings

| Area | Before Phase 4 Refinement | After Phase 4 Refinement |
|---|---|---|
| **Landing & Navigation** | Opened onto Onboarding upload wall; dense sidebar repeated model & telemetry stats; Reset ran immediately on click. | Lands directly on **Business Dashboard** (`7,043` default customers); clean sidebar icons (`📊`, `👤`, `📋`, `🎯`, `📈`), active gold highlight, compact status card, `Replace Dataset`, and confirmation-protected `Reset to Default` (`Yes, Reset` / `Cancel`). |
| **Header & Visual Clutter** | Stacked two dark metadata strips + eyebrow banner; multi-line HTML whitespace caused Markdown codeblock rendering regression (fixed cleanly). | Restrained single-line HTML headers (no blank-line indentation issues), compact 3-item Active Dataset banner, consistent button/card spacing. |
| **Dataset Onboarding** | Single flat view mixed template download, warnings, technical notes, and 22-col tables upfront; previously capped at `50,000` rows. | Clear **3-stage stepper** (`1. Upload CSV` → `2. Validate & Preview` → `3. Confirm & Process`), `50 MB / 250,000 records` guidance, gold `Download CSV Template`, collapsed optional notes/skipped rows, and clear validation errors. |
| **Single Prediction** | Exposed 4 KPIs plus always-visible SHAP charts & tables; raw `.iloc` loop slowed down above 50K rows; gauge `%` overlapped arc. | Search customer by ID across all active records (windowed in 250-item slices above 250 rows), 4-field snapshot, clear Risk Classification + Probability + centered gauge + plain-English note, and collapsed `"Why was this customer classified this way?"` TreeSHAP expander. |
| **Batch Prediction** | Rendered two tables (duplicate raw Data Preview + Predictions), 5 KPIs, 6 expanded filters, and 2 competing download buttons; secondary download buttons lacked high-contrast styling. | **3 compact KPIs**, primary search + risk-level filter, collapsed **`Advanced Filters`**, single paginated Customer Prediction table, and **one prominent gold `Download Predictions` button** exporting the complete dataset (`#171717` bold text on `#C8A24A`). |
| **Customer Risk Segmentation** | Threshold sliders and filter controls sat permanently expanded above metrics. | **3 clear tier KPIs** (count + `%` + retention meaning), distribution & probability charts, paginated table, single gold export, and sliders/filters cleanly tucked inside **`Risk Settings`**. |
| **Model Insights** | Stacked confusion matrix, ROC, gain, permutation, 6-model comparison, and active summary in one long technical scroll. | Selected Model callout + **5 holdout metrics with plain-English tooltips** upfront; `Confusion Matrix & ROC Curve`, `Feature Importance & Key Drivers`, `Model Comparison`, and separated `Active Dataset Prediction Summary` tucked into expanders. |

---

## 3. Files Modified & Key Responsibilities

| File | Key Changes Implemented |
|---|---|
| [`.streamlit/config.toml`](../.streamlit/config.toml) | Set `server.maxUploadSize = 50` alongside Noir + Gold dark theme. |
| [`src/inference.py`](../src/inference.py) | Set `MAX_UPLOAD_SIZE_BYTES = 50 * 1024 * 1024`, `MAX_BATCH_ROWS = 250_000`, `DEFAULT_INFERENCE_CHUNK_SIZE = 25_000`; added `get_process_memory_mb()`, `get_uploaded_file_size_bytes()`, `format_file_size()`; vectorized `assign_risk_segment()` & `sanitize_csv_export()`; implemented chunked pipeline inference + memory/error guards. |
| [`src/dataset_manager.py`](../src/dataset_manager.py) | Forwarded `chunk_size`, `file_size_bytes`, `processing_stats`, and `gc.collect()` recovery into `process_dataset_bundle()` cleanly. |
| [`app/theme.py`](../app/theme.py) | Updated Noir + Gold CSS (sidebar active indicator, compact cards, fixed `.stDownloadButton button` descendant selector so all download buttons show `#171717` on `#C8A24A`, accessible `#E0D0A8` disabled style), added `render_onboarding_stepper()` & shared NumPy-binned `build_binned_distribution_figure()`, fixed HTML block rendering (removed blank lines/indentation). |
| [`app/streamlit_app.py`](../app/streamlit_app.py) | Set Business Dashboard as main landing page (`show_onboarding = False`), added sidebar section icons, compact Active Dataset card, `Replace Dataset`, confirmation-protected `Reset to Default`, and session memory cleanup on switch. |
| [`app/views/dataset_onboarding.py`](../app/views/dataset_onboarding.py) | Implemented 3-stage onboarding workflow with `50 MB / 250,000` requirements, gold `Download CSV Template`, collapsed warnings/skipped rows, paginated preview, and single-custom-bundle memory cache management. |
| [`app/views/business_dashboard.py`](../app/views/business_dashboard.py) | Refined to 4 executive KPIs, `Actual vs. Predicted Churn`, `Churn by Contract Type`, `Customer Risk Distribution`, NumPy-binned `Monthly Charges Insights`, and collapsed `Explore Tenure & Payment Insights`. |
| [`app/views/single_prediction.py`](../app/views/single_prediction.py) | Added `Search customer by ID` + windowed lookup across 250,000 rows, 4-card Customer Snapshot, 2 outcome cards + centered gauge (`86.48%`), and collapsed `"Why was this customer classified this way?"` TreeSHAP section. |
| [`app/views/batch_prediction.py`](../app/views/batch_prediction.py) | Streamlined to 3 KPIs, search + risk filter, collapsed `Advanced Filters`, single paginated table, session-cached full CSV bytes, and single gold `Download Predictions` export button. |
| [`app/views/risk_segmentation.py`](../app/views/risk_segmentation.py) | Streamlined to 3 risk tier KPIs (count + `%` + action guidance), charts, paginated customer table, collapsed `Risk Settings` thresholds/filters, and single gold export. |
| [`app/views/model_insights.py`](../app/views/model_insights.py) | Upfront holdout KPIs with tooltips, fixed `1,409`-customer holdout isolation, 4 collapsed expanders separating diagnostics and active-dataset summaries. |
| [`tests/test_app_inference.py`](../tests/test_app_inference.py), [`tests/test_batch_analytics.py`](../tests/test_batch_analytics.py), [`tests/test_centralized_platform.py`](../tests/test_centralized_platform.py) | Added and updated tests for `10 MB`, `50 MB`, `250,000` & `250,001` boundaries, controlled chunking parity, `250K` pipeline/export, 5-view shared dataset consistency, confirmation-protected reset, and UI/UX refinement checks. |
| [`README.md`](../README.md) | Updated documentation, capacity notes (`50 MB / 250,000`), refreshed screenshot gallery, and explainability summary. |

---

## 4. Automated Test Results

- **Command:** `.\.venv\Scripts\python.exe -m pytest -v`
- **Result:** **43 passed, 0 failed, 0 skipped** (complete test coverage across path handling, data cleaning, EDA notebook outputs, stratified leakage-free model training, single/batch inference, upload limit bounds, chunked inference, AppTest 5-page flows, and Noir + Gold contrast CSS).

---

## 5. Live Browser Acceptance Testing Results (Redesigned App)

Verified live against the running Streamlit server across onboarding, `70K`, `250K`, unlabeled CSV, and default reset flows in a `1440x900` desktop viewport (`0` console errors, `0` page errors, `0` failed HTTP requests, `0` raw HTML blocks):

### A. Landing, Error States & 70K Upload Flow
- **Landing:** Opened directly on **Business Dashboard** showing `Default Dataset (cleaned_data.csv)` with `7,043` customers (`2,789` predicted churners, `39.60%` predicted churn rate, `2,241` high-risk customers).
- **Schema Error Check (`invalid_schema.csv`):** Flagged missing required feature columns cleanly (`Missing or Invalid Columns`).
- **Row Cap Rejection Check (`over_250k.csv` — `18.84 MB`, `250,001` rows):** Rejected cleanly with `Uploaded CSV contains 250,001 data records (excluding header), which exceeds the 250,000-record limit.`
- **Actual 70K CSV (`telco_churn_synthetic_70k_under_10mb.csv`):**
  - File size: `9.25 MB (9,700,050 bytes)`, `70,000` data records, `21` columns (`Validated · 70,000 Ready`).
  - Transitioned cleanly to Business Dashboard showing `70,000` Total Customers, `11,495` Predicted Churners (`16.42%` vs. `10.93%` actual), and `6,658` High-Risk Customers (`9.51%`).

### B. Full 250K Upload, Prediction, Export & 5-Section Verification (`synthetic_250k.csv`)
1. **Onboarding & Chunked Processing:**
   - Uploaded `synthetic_250k.csv` (`32.89 MB (34,490,529 bytes)`, `250,000` valid records, `21` columns).
   - Processed across `10` controlled batches of `25,000` rows cleanly without retraining or truncating any records.
2. **Business Dashboard (`250,000`):**
   - `Total Customers`: **`250,000`**
   - `Predicted Churners`: **`99,013`** (`150,987 predicted retained`)
   - `Predicted Churn Rate`: **`39.61%`** (historical actual: `26.53%` / `66,327` churners)
   - `High-Risk Customers`: **`79,551`** (`31.82%`)
   - Verified `Actual vs. Predicted Churn`, `Churn by Contract Type`, `Customer Risk Distribution`, `Monthly Charges Insights`, and expandable `Explore Tenure & Payment Insights`.
3. **Single Customer Prediction (`SYN250000`):**
   - Found `SYN250000` via `Search customer by ID` across `250,000` records.
   - Snapshot: `Month-to-month · 9 mo · $85.35`.
   - Outcome: **`High Risk`**, **`86.48%`** Churn Probability, centered Plotly gauge (`86.48%` non-overlapping), historical label `Yes`.
   - Expanded `"Why was this customer classified this way?"` and verified native XGBoost TreeSHAP attributes (`Contract = Month-to-month: +0.6698`, `tenure = 9: +0.3726`, etc.), plus manual custom prediction (`Predict Churn`).
4. **Batch Customer Prediction (`250,000` + Full Export):**
   - Verified `0` secondary upload boxes, single unified table, **3 KPIs** (`250,000` / `99,013` / `79,551`).
   - Tested collapsed `Advanced Filters` (`Contract = Month-to-month` + Search `High Risk` → `78,062` matches; `Reset Filters` → `250,000`), plus pagination (`Page 2 / 25000` → `Page 1 / 25000`).
   - Clicked single gold `Download Predictions (250,000 records · Full CSV)` button (`#171717` dark text on `#C8A24A`): downloaded `churn_predictions_full.csv` (**`39,554,929` bytes**, verified **`250,001` lines** = `1` header + **`250,000` exported records** `SYN000001`–`SYN250000` across `24` columns).
5. **Customer Risk Segmentation (`250,000`):**
   - Default thresholds (`< 30%`, `30%–60%`, `>= 60%`): `Low Risk = 115,482 (46.2%)`, `Medium Risk = 54,932 (22.0%)`, `High Risk = 79,586 (31.8%)` (`sum = 250,000`).
   - Tested collapsed `Risk Settings`: lowering `Medium / High Cutoff` to `0.50` dynamically updated counts (`Low = 115,482`, `Medium = 35,505`, `High = 99,013`) and distribution charts cleanly; restoring `0.60` and testing `Search = SYN250000` (`1` match) worked cleanly; confirmed gold `Download Segmented Customers` contrast.
6. **Model Insights (`250,000` + Unlabeled Guard):**
   - Authoritative holdout test metrics remained locked to the `1,409`-customer test split (`Accuracy = 0.7544`, `Precision = 0.5248`, `Recall = 0.7914`, `F1-Score = 0.6311`, `ROC-AUC = 0.8433`) with plain-English `?` tooltips.
   - All 4 expanders started collapsed and loaded cleanly when opened (`Confusion Matrix` `TN=767, FP=268, FN=78, TP=296`, `ROC Curve` `AUC=0.8433`, Feature Importance, 6-Model Comparison, and isolated `Active Dataset Prediction Summary`).
   - Tested uploading `custom_churn_unlabeled.csv` (`15` rows, **no `Churn` column**): verified Model Insights explicitly displayed `Active dataset accuracy metrics are not shown because this CSV does not contain valid actual Churn labels.` and never treated predicted labels as actual metrics.
7. **Reset Confirmation Workflow:**
   - Sidebar `Reset to Default` displayed `Restore the built-in 7,043 customer dataset?` with `Yes, Reset` / `Cancel`: clicking `Cancel` preserved `custom_churn_unlabeled.csv`, and clicking `Yes, Reset` restored `Default Dataset (cleaned_data.csv)` (`7,043` customers) across all views.

---

## 6. Performance, Memory & Artifact Integrity

- **Batch Inference & Binning:** Pre-split Scikit-Learn `Pipeline` transform in `25,000`-row chunks (`10` batches for `250K`), NumPy-binned histograms (`< 2 KB` JSON vs `> 3 MB` raw arrays), and `st.session_state` cached CSV export bytes keep `250,000`-row page navigation smooth.
- **Process Memory Management:** Single-custom-bundle cache clearing (`bundle_cache.clear()` + `gc.collect()`) prevents multi-250K accumulation across repeated uploads (`~702 MB` working set measured at `250K` active peak in pre-redesign telemetry check and verified cleanly responsive across all turns after redesign).
- **Updated Screenshots:**
  - `screenshots/app/00_dataset_onboarding.png`
  - `screenshots/app/01_business_dashboard.png`
  - `screenshots/app/02_single_prediction.png`
  - `screenshots/app/03_batch_prediction.png`
  - `screenshots/app/04_risk_segmentation.png`
  - `screenshots/app/05_model_insights.png`

---

## 7. Remaining Observations / Limitations (Non-Blocking)

1. **Browser Subagent 50 MiB Upload Attachment Cap:** In automated browser QA, attaching a `51.02 MB` (`53,500,014`-byte) test CSV directly via Playwright's `setInputFiles` hits the browser tool's own `50 MiB` (`52,428,800`-byte) sandbox transfer cap; `50 MB` pass and `> 50 MB` rejection are directly verified via `pytest` (`test_upload_limit_boundaries_250k_rows_and_50mb_and_streamlit_config`), alongside Streamlit dropzone displaying `50MB per file • CSV` via `.streamlit/config.toml`.
2. **4-Decimal Probability Rounding Edge (`0.014%` on 250K):** `Churn_Probability` is stored rounded to 4 decimals (`0.59997` → `0.6000`), so rows within `0.00005` of `0.60` (`35` rows out of `250,000` in `synthetic_250k.csv`) account for `79,551` High-Risk count on unrounded `assign_risk_segment` vs. `79,586` when re-sliced interactively from rounded `Churn_Probability` values in Risk Segmentation.
3. **Long Category String Cell Ellipsis:** Long strings like `Bank transfer (automatic)` visually truncate to `Bank transfer (automa` inside the compact TreeSHAP attribute table column width while showing in full on the adjacent bar chart axis.

---

## 8. Post-Deployment Cloud Verification Note (Stage 5)

Following Phase 4 sign-off and GitHub repository publication (`sairush55/customer-churn-analytics`, `Private`), the platform was deployed to **Streamlit Community Cloud** at **`https://customer-churn-analytics-qslix9y5fcmxyckbu5q4qm.streamlit.app/`** (shared **Public** while keeping the GitHub source repo `Private`) and verified end-to-end across Default (`7,043`), Invalid Schema, Over-`250K` Rejection, `70K` (`9.25 MB`), and `250K` (`32.89 MB`, `250,001`-line exported CSV) live cloud sessions; see [`reports/deployment_report.md`](deployment_report.md) and [`screenshots/app/06_deployed_cloud.png`](../screenshots/app/06_deployed_cloud.png), [`07_deployed_cloud_batch_70k.png`](../screenshots/app/07_deployed_cloud_batch_70k.png), [`08_deployed_cloud_public.png`](../screenshots/app/08_deployed_cloud_public.png).

**Acceptance Status:** **PASS — Phase 4 Finalization & Cloud Production Verification Complete.**
