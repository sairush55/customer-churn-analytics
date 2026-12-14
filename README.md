# Customer Churn Prediction & Analytics Platform

## 1. Project Overview

An end-to-end Python, scikit-learn, XGBoost, and Streamlit analytics platform built to analyze telecom customer churn drivers, score individual or batch customer records without data leakage, segment customers into actionable retention tiers, and surface clear business insights through a minimal **Noir + Gold SaaS interface**.

- **Live Deployed App (Streamlit Community Cloud):** [`https://customer-churn-analytics-qslix9y5fcmxyckbu5q4qm.streamlit.app/`](https://customer-churn-analytics-qslix9y5fcmxyckbu5q4qm.streamlit.app/) *(Public interactive demo; Python `3.14.11` container)*

> **Important Note:** Predicted churn classifications and probabilities estimate statistical risk learned from historical patterns—they are **not** guaranteed future customer outcomes.

---

## 2. Problem Statement

Acquiring a new telecom customer costs significantly more than retaining an existing subscriber, yet identifying at-risk accounts early across large subscriber bases requires combining reliable predictive modeling with an interface non-technical business teams can operate directly. This platform solves both sides: prioritizing **high churn recall** via a leak-free class-weighted XGBoost pipeline while presenting portfolio KPIs, single-customer TreeSHAP drivers, filterable batch tables, and configurable outreach tiers in one centralized workspace.

---

## 3. Key Features

1. **Business Dashboard (Main Landing Page):** Opens directly on the active dataset (`Default Dataset (cleaned_data.csv)` with `7,043` customers or any uploaded CSV up to `250,000` records) displaying 4 executive KPIs (`Total Customers`, `Predicted Churners`, `Predicted Churn Rate`, `High-Risk Customers`), `Actual vs. Predicted Churn` (shown strictly when real `Churn` labels exist), `Churn by Contract Type`, `Customer Risk Distribution`, and NumPy-binned billing/tenure distributions.
2. **Centralized 3-Stage Dataset Onboarding:** Accessed anytime via sidebar **`Replace Dataset`** (`1. Upload CSV` → `2. Validate & Preview` → `3. Confirm & Process`). Automatically updates all five sections from a single CSV upload without retraining, includes a **`Reset to Default`** action with confirmation, and handles invalid rows safely without crashing.
3. **Single Customer Prediction:** Searchable lookup by `customerID` across all active records (`250`-row windowing for massive uploads) plus a 19-feature manual entry form, Risk Classification card, centered Churn Probability gauge, plain-English summary, and collapsible `"Why was this customer classified this way?"` local TreeSHAP attributions.
4. **Batch Customer Prediction:** Automatically scores the active dataset in controlled chunks (`25,000` rows per batch) with 3 KPIs, search bar, risk-level filter, collapsible **`Advanced Filters`**, paginated styled table, and a single prominent gold **`Download Predictions`** CSV export preserving every original customer column plus `Predicted_Churn`, `Churn_Probability`, and `Risk_Category`.
5. **Customer Risk Segmentation:** Groups accounts into `Low Risk` (`< 30%`), `Medium Risk` (`30%–60%`), and `High Risk` (`≥ 60%`) with counts, percentages, probability charts, paginated table, single CSV export, and collapsible **`Risk Settings`** threshold sliders.
6. **Model Insights:** Displays the selected `XGBoost (Class-Weighted)` holdout test metrics (`Accuracy`, `Precision`, `Recall`, `F1-Score`, `ROC-AUC`) with plain-English tooltips upfront, while organizing Confusion Matrix & ROC Curve, Gain & Permutation Feature Importance, 6-model comparison, and separated active-dataset summaries inside expandable sections.

---

## 4. Screenshots

| Three-Stage Dataset Onboarding (`250K` Validated) | Business Dashboard (`250K` Active Dataset) |
|---|---|
| ![Dataset Onboarding](screenshots/app/00_dataset_onboarding.png) | ![Business Dashboard](screenshots/app/01_business_dashboard.png) |

| Single Customer Prediction & TreeSHAP | Batch Customer Prediction & Gold Export |
|---|---|
| ![Single Prediction](screenshots/app/02_single_prediction.png) | ![Batch Prediction Results](screenshots/app/03_batch_prediction.png) |

| Customer Risk Segmentation | Model Insights |
|---|---|
| ![Risk Segmentation](screenshots/app/04_risk_segmentation.png) | ![Model Insights](screenshots/app/05_model_insights.png) |

| Live Streamlit Cloud Deployment (`7,043` Default) | Live Cloud `70K` Batch Prediction |
|---|---|
| ![Deployed Cloud Public](screenshots/app/08_deployed_cloud_public.png) | ![Deployed Cloud 70K Batch](screenshots/app/07_deployed_cloud_batch_70k.png) |

---

## 5. Technology Stack

- **Language & Runtime:** Python (`3.14.8` verified locally; `scikit-learn==1.8.0` / `xgboost==3.4.1` compatible)
- **Data Processing:** `pandas==3.1.2`, `numpy==2.5.5`, `scipy==1.18.1`
- **Machine Learning & Serialization:** `scikit-learn==1.8.0`, `xgboost==3.4.1`, `joblib==1.6.0`
- **Web Interface & Interactive Charts:** `streamlit==1.68.0`, `plotly==7.2.0`
- **Development, Notebooks & QA (optional `requirements-dev.txt`):** `matplotlib==3.11.2`, `seaborn==0.13.2`, `nbformat==5.11.1`, `nbclient==0.11.0`, `ipykernel==7.4.0`, `pytest==9.2.0`

---

## 6. System Architecture

```text
User CSV Upload (max 50 MB / 250,000 records)
   └─► dataset_onboarding.py (UTF-8 parse, size/row guards, 19-feature schema checks)
          └─► src/dataset_manager.py + src/inference.py
                 ├─ Loads read-only models/best_churn_model.joblib (@st.cache_resource)
                 ├─ Scores valid rows in 25,000-row controlled chunks (no retraining)
                 └─ Stores single active_bundle in st.session_state
                        ├──► Business Dashboard (4 KPIs + NumPy-binned charts)
                        ├──► Single Customer Prediction (ID search + TreeSHAP pred_contribs)
                        ├──► Batch Customer Prediction (search/filters + full CSV export)
                        ├──► Customer Risk Segmentation (thresholds + tier export)
                        └──► Model Insights (locked 1,409-row holdout metrics + isolated summary)
```

- All project file paths resolve portably via `pathlib.Path` relative to module locations (`src/inspect_dataset.py:get_project_root()`) with zero hardcoded local drive paths.
- Uploaded CSV cells are formula-escaped (`=`, `+`, `-`, `@`, `\t`, `\r`) before export via `sanitize_csv_export()`.

---

## 7. Machine Learning Workflow

1. **Inspection (`src/inspect_dataset.py`):** Verified raw IBM Telco CSV (`7,043` × `21`, `0` duplicates, `11` blank strings in `TotalCharges`).
2. **Cleaning (`src/data_cleaning.py`):** Converted `TotalCharges` via `pd.to_numeric(..., errors="coerce")`, confirmed all `11` coerced `NaN` rows have `tenure == 0` and set them to `0.0` (no median imputation), dropped identifier `customerID`, and exported `data/processed/cleaned_data.csv` (`7,043` × `20`, `0` missing values).
3. **EDA (`notebooks/01_exploratory_data_analysis.ipynb`):** Documented `2.77 : 1` class imbalance (`73.46%` `No` vs. `26.54%` `Yes`) and contract/payment/tenure/charge patterns in `reports/eda_summary.md` and `screenshots/eda/`.
4. **Leak-Free Training & Selection (`src/preprocessing.py`, `src/train.py`, `src/evaluate.py`):** Stratified `80:20` train/test split (`random_state=42`, `5,634` train / `1,409` test); preprocessing (`SimpleImputer` + `StandardScaler` / `OneHotEncoder(handle_unknown="ignore")`) fitted strictly inside training folds/pipelines; `XGBoost (Class-Weighted)` selected on actual holdout test performance (`Recall = 0.7914`, `ROC-AUC = 0.8433`).

---

## 8. Dataset Information

- **Source File:** `data/raw/telco_customer_churn.csv` (`7,043` rows × `21` columns, IBM Telco Customer Churn benchmark; anonymized synthetic/benchmark customer IDs).
- **Cleaned Default File:** `data/processed/cleaned_data.csv` (`7,043` rows × `20` columns, `0` missing values; `19` input features + `Churn` target).
- **Target Distribution:** `5,174` retained (`No`, `73.46%`) vs. `1,869` churned (`Yes`, `26.54%`).

---

## 9. Model Evaluation Metrics (Holdout Test Split, `n = 1,409`)

| Model | Accuracy | Precision | Recall (Churn) | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| **XGBoost (Class-Weighted)** *(Selected)* | 0.7544 | 0.5248 | **0.7914** | 0.6311 | 0.8433 |
| Logistic Regression (Class-Weighted) | 0.7381 | 0.5043 | 0.7834 | 0.6136 | 0.8416 |
| Random Forest (Class-Weighted) | 0.7686 | 0.5467 | 0.7513 | 0.6329 | 0.8416 |
| Logistic Regression (Baseline) | 0.8055 | 0.6572 | 0.5588 | 0.6040 | 0.8421 |
| XGBoost (Baseline) | 0.8027 | 0.6611 | 0.5267 | 0.5863 | 0.8436 |
| Random Forest (Baseline) | 0.8013 | 0.6643 | 0.5080 | 0.5758 | 0.8416 |

- **Holdout Confusion Matrix (`XGBoost (Class-Weighted)`):** `TN = 767`, `FP = 268`, `FN = 78`, `TP = 296`.
- **Probability Meaning:** Predicted probabilities reflect relative churn propensity under historical training distributions, not deterministic certainty.

---

## 10. Installation Instructions

### Production Runtime Only (Minimal / Streamlit Community Cloud)
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Full Development Environment (Tests, Notebooks & Offline Plots)
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

---

## 11. Local Execution & Testing

- **Launch Streamlit Application:**
  ```powershell
  .\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
  ```
- **Run Complete Test Suite (`43` tests):**
  ```powershell
  .\.venv\Scripts\python.exe -m pytest -v
  ```
- **Optional Pipeline Scripts:** `src/inspect_dataset.py`, `src/data_cleaning.py`, `src/train.py`.

---

## 12. CSV Upload Specifications & Hosting Notes

- **Supported Format:** UTF-8 `.csv`
- **Configured Limits:** Maximum **50 MB** (`server.maxUploadSize = 50` in `.streamlit/config.toml`) and **250,000 data records** (excluding header row).
- **Required Columns (`19` features):** `gender`, `SeniorCitizen` (`0`/`1`), `Partner`, `Dependents`, `tenure` (`>= 0` int), `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges` (`>= 0`), `TotalCharges` (`>= 0`).
- **Optional Columns:** `customerID` (preserved in display/exports, excluded from model inputs) and `Churn` (`Yes`/`No`; enables side-by-side actual vs. predicted analytics without altering holdout test metrics). Extra custom columns are preserved in exported CSVs.
- **Hosting Resource Reality Check:** Locally verified peak RSS is `~214.5 MB` (`7,043` default), `~277.5–378 MB` (`70K` rows), and `~388 MB` ML working set / `~702 MB` live browser session (`250K` rows). On **Streamlit Community Cloud** (`~1 GB` baseline container RAM), both `70K` (`9.25 MB`) and a single-user `250K` (`32.89 MB`, `250,001`-line CSV export) run succeeded cleanly during live verification; however, concurrent multi-user `40–50 MB / 250K` uploads can still approach the shared `1 GB` container ceiling—for heavy multi-user `250K` production traffic, deploy to a `2–4 GB` RAM container (e.g., paid Streamlit tier or Cloud Run/Docker).

---

## 13. Project Structure

```text
Churn/
├── .streamlit/config.toml            # Noir + Gold theme + maxUploadSize = 50
├── .gitignore                        # Excludes .venv/secrets/temp files; keeps model + default CSVs
├── app/
│   ├── __init__.py
│   ├── streamlit_app.py              # Main Streamlit entrypoint (Business Dashboard landing)
│   ├── theme.py                      # Centralized Noir + Gold CSS, stepper, & NumPy charts
│   └── views/
│       ├── dataset_onboarding.py     # 3-stage centralized CSV upload & validation
│       ├── business_dashboard.py     # 4 KPIs, actual/predicted charts & risk distribution
│       ├── single_prediction.py      # Searchable ID lookup, gauge & collapsed TreeSHAP
│       ├── batch_prediction.py       # 3 KPIs, collapsed filters, pagination & full CSV export
│       ├── risk_segmentation.py      # Low/Medium/High tiers & collapsed Risk Settings
│       └── model_insights.py         # Holdout metrics, tooltips & collapsed diagnostics
├── data/
│   ├── raw/telco_customer_churn.csv
│   └── processed/cleaned_data.csv
├── models/
│   ├── best_churn_model.joblib       # 332 KB ColumnTransformer + XGBoost (Class-Weighted)
│   └── model_metadata.json
├── notebooks/
│   └── 01_exploratory_data_analysis.ipynb
├── reports/
│   ├── eda_summary.md
│   ├── model_comparison.csv
│   ├── imbalance_cv_comparison.csv
│   ├── model_evaluation_report.md
│   ├── final_project_audit.md
│   ├── phase4_final_acceptance_report.md
│   ├── github_readiness_report.md
│   └── deployment_report.md
├── screenshots/
│   ├── app/                          # Verified Noir + Gold local & live cloud screenshots
│   ├── eda/                          # 6 EDA PNGs
│   └── modeling/                     # 3 modeling evaluation PNGs
├── src/
│   ├── schema.py
│   ├── inspect_dataset.py
│   ├── data_cleaning.py
│   ├── preprocessing.py
│   ├── evaluate.py
│   ├── train.py
│   ├── inference.py
│   ├── dataset_manager.py
│   └── batch_analytics.py
├── tests/                            # 43 automated pytest checks across 7 modules
├── requirements.txt                  # Lean production runtime dependencies
├── requirements-dev.txt              # Adds matplotlib, seaborn, jupyter & pytest
└── README.md
```

---

## 14. Limitations

- **Propensity ≠ Causation:** Feature importances and TreeSHAP contributions explain model associations across correlated attributes (`Contract`, `tenure`, `TotalCharges`, `MonthlyCharges`), not causal guarantees.
- **Precision–Recall Tradeoff:** Class weighting raises churn recall to **79.14%** at **52.48%** precision; retention outreach should rely on supportive incentives rather than punitive action.
- **4-Decimal Probability Rounding Edge:** Stored `Churn_Probability` is rounded to 4 decimals, which can shift `~0.01%` of boundary records (`~0.59997` → `0.6000`) when re-bucketing interactively in Risk Segmentation.

---

## 15. Future Improvements

- Add probability calibration (`CalibratedClassifierCV`) and profit-optimal threshold tuning using customer lifetime value (CLV).
- Add automated data-drift detection on uploaded customer batches and containerized multi-worker scaling (`>= 2 GB` RAM) for high-concurrency `250K`-row enterprise workloads.
