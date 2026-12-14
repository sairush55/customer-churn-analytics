# Final Project Audit Report — Customer Churn Prediction & Analytics Platform

**Audit Date:** 2026-12-13  
**Workspace:** Repository root  
**Environment:** Windows (Python `3.14.8`, `.venv`, `uv 0.12.23`)  

---

## 1. Project Architecture Review

- **Status:** **PASS**
- **Structure Verified:**
  - `app/`: [streamlit_app.py](file:///d:/Churn/app/streamlit_app.py) entrypoint + modular views in `app/views/` ([business_dashboard.py](file:///d:/Churn/app/views/business_dashboard.py), [single_prediction.py](file:///d:/Churn/app/views/single_prediction.py), [batch_prediction.py](file:///d:/Churn/app/views/batch_prediction.py), [risk_segmentation.py](file:///d:/Churn/app/views/risk_segmentation.py), [model_insights.py](file:///d:/Churn/app/views/model_insights.py)).
  - `src/`: [schema.py](file:///d:/Churn/src/schema.py), [inspect_dataset.py](file:///d:/Churn/src/inspect_dataset.py), [data_cleaning.py](file:///d:/Churn/src/data_cleaning.py), [preprocessing.py](file:///d:/Churn/src/preprocessing.py), [evaluate.py](file:///d:/Churn/src/evaluate.py), [train.py](file:///d:/Churn/src/train.py), [inference.py](file:///d:/Churn/src/inference.py).
  - `data/`: Unmodified raw CSV (`data/raw/telco_customer_churn.csv`) and cleaned CSV (`data/processed/cleaned_data.csv`).
  - `models/`: [best_churn_model.joblib](file:///d:/Churn/models/best_churn_model.joblib) and [model_metadata.json](file:///d:/Churn/models/model_metadata.json).
  - `notebooks/`: Executed [01_exploratory_data_analysis.ipynb](file:///d:/Churn/notebooks/01_exploratory_data_analysis.ipynb).
  - `reports/`: [eda_summary.md](file:///d:/Churn/reports/eda_summary.md), [imbalance_cv_comparison.csv](file:///d:/Churn/reports/imbalance_cv_comparison.csv), [model_comparison.csv](file:///d:/Churn/reports/model_comparison.csv), [model_evaluation_report.md](file:///d:/Churn/reports/model_evaluation_report.md), and this audit report.
  - `screenshots/`: `eda/` (`6` PNGs), `modeling/` (`3` PNGs), and `app/` (`5` UI PNGs).
  - `tests/`: [test_dataset_path.py](file:///d:/Churn/tests/test_dataset_path.py), [test_data_cleaning.py](file:///d:/Churn/tests/test_data_cleaning.py), [test_eda_outputs.py](file:///d:/Churn/tests/test_eda_outputs.py), [test_model_training.py](file:///d:/Churn/tests/test_model_training.py), [test_app_inference.py](file:///d:/Churn/tests/test_app_inference.py).
- **Portability & Imports:** All paths resolve cleanly via `pathlib.Path` relative to script location (`get_project_root()`); zero hardcoded local drive paths in `src/` or `app/`; `pip check` reported `No broken requirements found.`
- **External Test File Check:** Searched the repository root for `churn_batch_test_sample.csv` — not present in the workspace, so batch testing used realistic synthetic/derived CSV fixtures plus live browser CSV uploads.

---

## 2. Dataset Validation Results

- **Status:** **PASS**
- **Raw Dataset (`data/raw/telco_customer_churn.csv`):**
  - Shape: **7,043 rows × 21 columns**
  - SHA-256: `88be4b93fbe0cc83421af1c503794c97c342eca914c1576db7c276e61d61358a` (verified unmodified)
  - `NaN` count: `0`; Duplicate rows: `0`; Unique `customerID` values: `7,043`
  - Target (`Churn`) distribution: `No` = `5,174` (`73.46%`), `Yes` = `1,869` (`26.54%`)
  - `TotalCharges` coercion (`pd.to_numeric(..., errors="coerce")`): identified **11** blank/coerced `NaN` rows; confirmed all **11 of 11** had `tenure == 0` (`{0: 11}`), and replaced them with `0.0` (no median imputation applied).
- **Cleaned Dataset (`data/processed/cleaned_data.csv`):**
  - Shape: **7,043 rows × 20 columns** (`19` features + `Churn`)
  - SHA-256: `a25fd0443cde12218528ba250186e3b29318b0fd9b7802f2b806e1a9eacef2b4` (verified unmodified)
  - Missing values: `0`; `customerID` removed: `True`; `TotalCharges` dtype: `float64`; all 11 zero-tenure rows have `TotalCharges == 0.0`.

---

## 3. Machine Learning Pipeline Verification

- **Status:** **PASS**
- **Split & Leakage Checks:**
  - Stratified 80:20 split (`random_state=42`): **5,634** train rows (`26.5353%` positive) and **1,409** test rows (`26.5436%` positive).
  - Unfitted `ColumnTransformer` (`src/preprocessing.py`) is wrapped inside each `Pipeline` and fitted **only** on `X_train` (verified by automated scaler-mean test).
  - 5-fold `StratifiedKFold` class-imbalance comparison (Baseline vs. Class-Weighted vs. Train-Fold Oversampling) ran strictly inside `X_train`.
- **Saved Model Verification (`models/best_churn_model.joblib`):**
  - Selected model: **`XGBoost (Class-Weighted)`** (`XGBClassifier`, `classes_ = [0, 1]`, positive class `"Yes"` mapped to index `1`).
  - Pipeline steps: `['preprocessor', 'classifier']` (`45` transformed features).
  - Live holdout evaluation (`X_test`, `1,409` rows) matched [model_metadata.json](file:///d:/Churn/models/model_metadata.json) exactly:
    - **Accuracy:** `0.7544`
    - **Precision:** `0.5248`
    - **Recall:** `0.7914`
    - **F1-Score:** `0.6311`
    - **ROC-AUC:** `0.8433`
    - **Confusion Matrix:** `TN=767`, `FP=268`, `FN=78`, `TP=296`

---

## 4. Dashboard Testing Results

- **Status:** **PASS**
- Verified both via `AppTest` and live browser (`http://localhost:8501`, `1440x900` and `649x658`):
  - KPI cards match dataset exactly: Total Customers `7,043`, Overall Churn Rate `26.54%`, Churned Customers `1,869`, Retained Customers `5,174`.
  - All 5 Plotly charts rendered cleanly with exact hover/bar values (`Contract` churn rates: `Month-to-month` `42.71%`, `One year` `11.27%`, `Two year` `2.83%`; `PaymentMethod` churn rates: `Electronic check` `45.29%`, `Mailed check` `19.11%`, `Bank transfer (automatic)` `16.71%`, `Credit card (automatic)` `15.24%`).
  - Empty-DataFrame and missing-column guards verified via `AppTest`.
  - Screenshot: [screenshots/app/01_business_dashboard.png](file:///d:/Churn/screenshots/app/01_business_dashboard.png).

---

## 5. Single Prediction Testing Results

- **Status:** **PASS**
- Verified all 19 input fields in the 3-column form and tested valid inputs, boundary values (`tenure=0`, `MonthlyCharges=0.0`, `TotalCharges=0.0`, `tenure=72`), missing keys, blanks, negative values, booleans, fractional tenure, and invalid categories.
- Live browser test (`Sample High-Risk Profile`):
  - `Predicted Class`: `Churn: Yes`
  - `Churn Probability`: `91.63%`
  - `Default Risk Tier`: `High Risk`
  - `Retention Probability`: `8.37%`
  - Gauge chart and statistical risk (non-certainty) explanation rendered cleanly with zero truncation after fixing the initial 3-column layout squeeze into a `2x2` grid.
  - Screenshot: [screenshots/app/02_single_prediction.png](file:///d:/Churn/screenshots/app/02_single_prediction.png).

---

## 6. Batch Prediction Testing Results

- **Status:** **PASS**
- Verified via automated unit tests (`validate_uploaded_csv_file`, `predict_batch_customers`, `sanitize_csv_export`) and live browser upload/download (`sample_batch_customers.csv` with `5` valid rows, extra `Region` column, and `1` invalid row `BATCH-BAD`):
  - Uploaded `6` rows → `5` valid rows scored, `1` invalid row (`BATCH-BAD`: `TotalCharges must be numeric (got 'invalid_num').`) cleanly isolated without crashing.
  - Preserved original columns (`customerID`, `Region`, and all `19` features) and appended `Predicted_Churn`, `Churn_Probability`, `Risk_Category`.
  - Verified CSV download (`churn_batch_predictions.csv`, `992` bytes) and reopened/validated CSV round-trip contents.
  - Verified edge cases in `pytest`: missing required columns, extra columns, whitespace/duplicate column headers, empty CSV, invalid data types, missing values, duplicate `customerID` warning, 1-row CSV, large CSV (`35,215` rows), and corrupted non-UTF-8 CSV.
  - Screenshot: [screenshots/app/03_batch_prediction.png](file:///d:/Churn/screenshots/app/03_batch_prediction.png).

---

## 7. Risk Segmentation Testing Results

- **Status:** **PASS**
- Verified on the `7,043`-row cohort at default cutoffs (`0.30` / `0.60`):
  - **Low Risk:** `3,254` (`46.20%`, observed historical churn `2.98%`)
  - **Medium Risk:** `1,548` (`21.98%`, observed historical churn `24.61%`)
  - **High Risk:** `2,241` (`31.82%`, observed historical churn `62.07%`)
- Verified live slider adjustment (`0.25` / `0.60`) updated counts immediately (`2,952` Low / `1,850` Medium / `2,241` High), operational disclaimer is clearly displayed, and automated tests verify exact boundary comparisons and invalid threshold rejection.
- Screenshot: [screenshots/app/04_risk_segmentation.png](file:///d:/Churn/screenshots/app/04_risk_segmentation.png).

---

## 8. Model Insights Testing Results

- **Status:** **PASS**
- Verified actual metrics (`Recall: 0.7914`, `Precision: 0.5248`, `F1: 0.6311`, `ROC-AUC: 0.8433`, `Accuracy: 0.7544`), confusion matrix heatmap (`767 / 268 / 78 / 296`), and 6-model comparison chart & table.
- Verified real explainability without `shap` (using saved XGBoost gain importance + test-split `permutation_importance` with `scoring="recall"`):
  - Top 3 XGBoost Gain Features: `Contract_Month-to-month` (`34.7%`), `InternetService_Fiber optic` (`7.1%`), `OnlineSecurity_No` (`5.3%`).
  - Top 3 Test-Split Permutation Features: `Contract`, `tenure`, `TotalCharges`.
- Limitations & responsible-use guidance displayed clearly (association vs. causation, correlated features, global vs. individual decisions, precision-recall tradeoff).
- Missing/empty artifact handling verified via `AppTest`.
- Screenshot: [screenshots/app/05_model_insights.png](file:///d:/Churn/screenshots/app/05_model_insights.png).

---

## 9. UI/UX Review

- **Status:** **PASS**
- Clean dark-theme alignment, sidebar navigation, consistent spacing, clear typography, responsive collapsing sidebar (`649x658`) and balanced multi-column desktop layout (`1440x900`).
- **UI Defects Found & Fixed During Audit:**
  1. Single Prediction top 3 KPI cards truncated labels/values beside the gauge chart → refactored into a `2x2` grid (`0` truncation verified).
  2. Batch Prediction 4th KPI card truncated `2 (39.8% a...` and appended prediction columns were hidden off-screen right → moved average risk to delta sub-badge (`delta_color="off"`) and ordered `customerID`, `Predicted_Churn`, `Churn_Probability`, `Risk_Category` first in the preview table.
  3. Risk Segmentation metric deltas showed green upward arrows on `High Risk` → set `delta_color="off"`.

---

## 10. Security Review

- **Status:** **PASS**
- **Controls Verified:**
  - **Upload validation (`validate_uploaded_csv_file`):** Enforces `.csv` extension, rejects 0-byte files, enforces `10 MB` size limit and `50,000`-row limit, safely handles `EmptyDataError`, `ParserError`, and `UnicodeDecodeError`.
  - **CSV Formula Injection Defense (`sanitize_csv_export`):** Escapes leading `=`, `+`, `-`, `@`, `\t`, `\r` in text cells on exported CSVs.
  - **Serialization Safety:** `joblib.load()` reads only the trusted local artifact `models/best_churn_model.joblib`; user uploads are parsed strictly as data via `pandas.read_csv()` and never executed or unpickled.
  - **Error & Secret Hygiene:** Static scan confirmed zero hardcoded secrets, tokens, or local Windows drive paths in `src/` or `app/`; UI catch blocks display user-friendly messages instead of raw stack traces or host paths.

---

## 11. Performance Measurements

All benchmarks were directly measured in `.venv` (`Python 3.14.8`, `XGBoost 3.4.1`, `scikit-learn 1.8.0`):

| Operation | Baseline (Before Audit Fix) | Post-Fix Measured | Notes |
|---|---:|---:|---|
| Streamlit server cold health ready | — | **2.066 s** | Measured via `/_stcore/health` |
| `src.inference` import | 4.804 s | **1.914 s** | Lazy-imported `src.train` |
| Model + metadata load | 0.104 s | **0.074 s** | Cached once via `@st.cache_resource` |
| Single-customer prediction | 0.0532 s | **0.0288 s** | ~29 ms per call |
| 1,000-row batch validation + scoring | 0.367 s | **0.099 s** | Vectorized batch validation |
| 7,043-row batch validation + scoring | 2.091 s | **0.338 s** | **6.2x speedup** after vectorization |
| 35,215-row large CSV batch scoring | — | **1.638 s** | 5× full Telco dataset |
| XGBoost gain importance extraction | 0.0169 s | **0.0078 s** | Direct from saved model |
| Test permutation importance | 10.066 s (`n=10`) | **6.512 s (`n=5`)** | Cached once via `@st.cache_data` |
| Process Memory (RSS) | 88.6 → 219.9 MB | **88.6 → 215.9 MB** | Measured via `psutil` |

---

## 12. Automated Test Results

- **Status:** **PASS** (executed after final code & documentation edits)
- **Command:** `.\.venv\Scripts\python.exe -m pytest -v`
- **Total Tests:** `29` | **Passed:** `29` | **Failed:** `0` | **Skipped:** `0`
- **Breakdown:**
  - `tests/test_dataset_path.py`: `6/6` passed
  - `tests/test_data_cleaning.py`: `5/5` passed
  - `tests/test_eda_outputs.py`: `4/4` passed
  - `tests/test_model_training.py`: `5/5` passed
  - `tests/test_app_inference.py`: `9/9` passed (including `AppTest` rendering all 5 pages + empty-data view resilience + upload/CSV export security)

---

## 13. Bugs Discovered

1. **Batch Output Schema & Dropped Extra Columns (`src/inference.py`):** Extra user columns were stripped and prediction columns used lowercase `predicted_churn`, `churn_probability`, `risk_segment` instead of `Predicted_Churn`, `Churn_Probability`, `Risk_Category`.
2. **Row-by-Row Validation Bottleneck (`src/inference.py`):** `df.iterrows()` made 7,043-row batch scoring take `2.091s`.
3. **Missing Upload Size/Row/Formula-Injection Guards (`app/views/batch_prediction.py`, `src/inference.py`):** Uploaded CSVs lacked size/row caps, duplicate-header checks, and export formula-injection sanitization.
4. **Empty-Data / Missing-Artifact UI Gaps (`app/views/business_dashboard.py`, `app/views/model_insights.py`):** Passing empty DataFrames or missing comparison tables could raise uncaught exceptions.
5. **UI Truncation & Misleading Delta Colors (`app/views/single_prediction.py`, `batch_prediction.py`, `risk_segmentation.py`):** Narrow 3-column summary cards truncated text (`Chu...`, `39.8% a...`) and `High Risk` displayed green upward arrows.
6. **Stale `README.md` & Missing Live UI Screenshots:** `README.md` still described Phase 4 as unstarted and `screenshots/app/` did not exist yet.

---

## 14. Fixes Implemented

1. Vectorized `validate_and_prepare_batch_df()` (`0.338s` for `7,043` rows), preserved all extra columns, normalized/validated column headers, warned on duplicate `customerID`s, and standardized outputs to `Predicted_Churn`, `Churn_Probability`, `Risk_Category`.
2. Added `validate_uploaded_csv_file()` (10 MB / 50,000-row limits, `.csv` & UTF-8 checks) and `sanitize_csv_export()` (formula-injection escaping).
3. Added empty-data and missing-column guards across `business_dashboard.py`, `risk_segmentation.py`, `model_insights.py`, and safe user-facing errors in `streamlit_app.py`.
4. Refactored `single_prediction.py` into a `2x2` metric layout, reordered preview columns and fixed metric delta truncation/color in `batch_prediction.py` and `risk_segmentation.py`.
5. Lazy-imported `src.train` inside `compute_permutation_importance_on_test()`, reducing `src.inference` import time from `4.804s` to `1.914s`.
6. Captured all 5 live UI screenshots under `screenshots/app/`, expanded automated tests to `29` passing cases, and updated `README.md` and `requirements.txt`.

---

## 15. Remaining Limitations

1. **External sample CSV (`churn_batch_test_sample.csv`):** Not present in the workspace, so batch testing used derived fixtures and live browser sample uploads instead.
2. **SHAP Not Installed:** Environment uses saved XGBoost gain importances + test-set `permutation_importance` (with clear correlation/non-causality caveats) rather than `shap`.
3. **Host Windows Application Control Constraint:** `scikit-learn==1.8.0` is intentionally pinned in `requirements.txt` because `1.10.0`'s `_isfinite` extension is blocked by the host's Windows Application Control policy; always run project commands using `.\.venv\Scripts\python.exe`.
4. **Class-Weight Precision–Recall Tradeoff:** Model prioritizes churn recall (`0.7914`) with `0.5248` precision, meaning false positives occur and predictions must guide supportive retention outreach only.

---

## 16. Final Acceptance Status

| Feature / Area | Status | Notes |
|---|---|---|
| Project Structure & Environment | **PASS** | All modules, `.venv`, `requirements.txt`, `pip check` verified |
| Raw & Cleaned Dataset Integrity | **PASS** | Both CSVs verified (`7,043×21` raw, `7,043×20` cleaned, hashes unchanged) |
| ML Pipeline & Saved Model | **PASS** | `XGBoost (Class-Weighted)` verified (`Recall 0.7914`, `ROC-AUC 0.8433`, zero leakage) |
| A. Business Dashboard | **PASS** | KPIs, 5 Plotly charts, empty/error guards, live browser verified |
| B. Single Customer Prediction | **PASS** | All 19 fields, validation, probability gauge, uncertainty note, live verified |
| C. Batch Customer Prediction | **PASS** | Upload validation, `Region` preserved, `BATCH-BAD` quarantined, CSV downloaded & verified |
| D. Customer Risk Segmentation | **PASS** | Interactive sliders, counts/percentages, operational disclaimer, live verified |
| E. Model Insights | **PASS** | Actual metrics, 6-model table/chart, gain & permutation importance, limitations, live verified |
| UI/UX & Security Hardening | **PASS** | Truncation fixed, `10 MB` cap, formula escaping, safe errors |
| Performance Benchmarks | **PASS** | Startup `2.066s`, single `0.0288s`, 7k batch `0.338s`, 35k batch `1.638s` |
| Automated Testing (`pytest`) | **PASS** | `29/29` passed |
| Documentation & Screenshots | **PASS** | `README.md` updated + 5 UI screenshots saved |

### Summary
- **Total features/areas tested:** 12
- **Features passed:** 12
- **Features partially passed:** 0
- **Features failed:** 0
- **Bugs fixed:** 6
- **Remaining issues:** 0 blocking issues (optional enhancements: `shap` if desired later; keep running via `.\.venv\Scripts\python.exe` due to Windows Application Control)
- **Exact command to run the application:**
  ```powershell
  .\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
  ```
- **Phase 4 completion status:** **Ready and verified complete.**
