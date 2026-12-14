# Stage 4 & Stage 5 Deployment & Production Acceptance Report (Streamlit Community Cloud)

## 1. Deployment Configuration Summary

| Setting / Artifact | Configured / Observed Value | Status |
|---|---|---|
| **Public Application URL** | `https://customer-churn-analytics-qslix9y5fcmxyckbu5q4qm.streamlit.app/` | **LIVE & PUBLIC** |
| **App Sharing Visibility** | `This app is public and searchable` (`POST /api/v2/app/visibility -> HTTP 204`; globe icon active) | **Verified Public** |
| **GitHub Source Repository** | `https://github.com/sairush55/customer-churn-analytics` (`Private` repo, branch `main`, initial root commit `3d77698`) | **Pushed & Linked** |
| **Main Entrypoint** | `app/streamlit_app.py` | Verified (portable `Path` resolution) |
| **Cloud Container Runtime** | Python `3.14.11` (`uv` installed 41 clean packages from `requirements.txt`) | **Verified Live** |
| **Streamlit Config** | `.streamlit/config.toml` (`[server] maxUploadSize = 50` + Noir & Gold theme) | Verified (`50MB per file • CSV`) |
| **Model & Pipeline Artifact** | `models/best_churn_model.joblib` (`340,154` bytes / `332 KB`, `XGBoost (Class-Weighted)`) | Untouched; verified via SHA-256 |
| **Default Dataset Artifact** | `data/processed/cleaned_data.csv` (`901,471` bytes / `880 KB`, `7,043 × 20`) | Untouched; verified via SHA-256 |
| **Upload Limits Preserved** | `50 MB` max file size / `250,000` data records (excluding header) | Verified locally & live on cloud |

---

## 2. Stage 5 Production Acceptance Testing (`customer-churn-analytics-qslix9y5fcmxyckbu5q4qm.streamlit.app`)

All Stage 5 tests were executed directly against the hosted Streamlit Community Cloud URL (`0` Streamlit app exceptions, `0` failed inference/upload actions):

### A. Public Access, Default `7,043`-Record Verification & Responsive Layout
- **Public Visibility Fix:** Streamlit Community Cloud initially defaulted the app to private ("Only specific people can view") because it deployed from a `Private` GitHub repository, causing an access wall outside the owner session. Switched app sharing to **`This app is public and searchable`** while keeping `sairush55/customer-churn-analytics` **`Private`**. Direct navigation opened cleanly to **Business Dashboard** with zero login prompt (`08_deployed_cloud_public.png`). *(Note: browser sandbox contexts share outer-shell session cookies, so independent browser confirmation verified Settings -> Sharing `"This app is public and searchable"` + HTTP 204 save + direct anonymous load.)*
- **Business Dashboard (`Default Dataset (cleaned_data.csv)`):** Verified `Total Customers = 7,043`, `Predicted Churners = 2,789` (`4,254 predicted retained`), `Predicted Churn Rate = 39.60%` (`Actual: 26.54%`), `High-Risk Customers = 2,241` (`31.82%`), historical `1,869 actual churners (26.54%)` clearly separated, and `6` Plotly visualizations rendered cleanly (`06_deployed_cloud.png`).
- **Single Customer Prediction (`Default`):** Searched `Row #12` (`Two year`), verified `Low Risk`, `1.14%` Churn Probability, and expandable native TreeSHAP attributions.
- **Batch Customer Prediction (`Default`):** Verified `7,043` records, pagination, search/filters, and gold `Download Predictions` export.
- **Customer Risk Segmentation (`Default`):** Adjusted `Medium / High Cutoff` threshold slider (`0.50` -> `0.60`), verifying live dynamic tier recalculation across all `7,043` accounts.
- **Model Insights:** Verified locked `1,409`-customer holdout test metrics (`Accuracy: 0.7544`, `Precision: 0.5248`, `Recall: 0.7914`, `F1-Score: 0.6311`, `ROC-AUC: 0.8433`) alongside collapsed Confusion Matrix, ROC Curve, Feature Importance, and Model Comparison expanders.
- **Responsive Viewport (`390×844` Mobile):** Verified clean vertical stacking, full KPI legibility, and `0` Streamlit exceptions.

### B. Validation Guards & Rejection Checks (Live Cloud)
- **Dropzone & Limits Card:** Displayed `Limit 50MB per file • CSV` and onboarding limits `Maximum File Size: 50 MB`, `Maximum Records: 250,000`.
- **Invalid Schema (`invalid_schema.csv`):** Rejected cleanly with schema validation alert without crashing the container.
- **Row Cap Exceeded (`over_250k.csv` — `18.84 MB`, `250,001` rows):** Rejected cleanly for exceeding the `250,000`-record ceiling before scoring.

### C. Actual `70K` Production Workflow (`telco_churn_synthetic_70k_under_10mb.csv`)
- **Upload & Processing:** `9.25 MB`, `70,000` records, `21` columns validated and scored across all 5 active pages.
- **Business Dashboard:** `70,000` Total Customers, `11,495` Predicted Churners, `16.42%` Predicted Churn Rate, `6,658` High-Risk Customers.
- **Batch Export (`07_deployed_cloud_batch_70k.png`):** Verified `70,000` records shown (`Page 1 / 7000`); exported CSV verified at **`70,001` lines** (`1` header + `70,000` rows, `24` columns, `11,101,193` bytes).

### D. Full `250K` Production Stress Test (`synthetic_250k.csv`)
- **Upload & Stage 2 Validation:** `synthetic_250k.csv` (`32.89 MB` / `34,490,529` bytes) uploaded and validated (`250,000` rows, `21` columns, `Validated · 250,000 Ready`) in `~29.4 s`.
- **Hosted Execution (`10` chunks of `25,000` rows):** Completed on the live Streamlit Community Cloud container with **zero crashes, restarts, or app errors**:
  - **Business Dashboard (`250,000`):** `250,000` Total Customers, `99,013` Predicted Churners (`150,987` retained), `39.61%` Predicted Churn Rate (`Actual: 26.53%`; `66,327` actual churners), `79,551` High-Risk Customers (`31.82%`).
  - **Single Customer Prediction (`SYN250000`):** Verified `High Risk`, **`86.48%`** Churn Probability, `Yes` historical label, and TreeSHAP attribution (`Contract: Month-to-month +0.6698`, `tenure: 9 +0.3726`).
  - **Batch Prediction & Full Export:** Paginated (`Page 2 / 25000` -> `Page 1 / 25000`); exported `churn_predictions_full_7.csv` verified on disk at **`39,304,928` bytes**, **`250,001` lines** (`1` header + `250,000` records `SYN000001`–`SYN250000`, `24` columns; row `SYN250000` = `Yes,Yes,0.8648,High Risk`).
  - **Customer Risk Segmentation (`250,000`):** `Low Risk: 115,482 (46.2%)`, `Medium Risk: 54,932 (22.0%)`, `High Risk: 79,586 (31.8%)`.
  - **Model Insights (`250,000`):** Original holdout metrics remained unchanged (`0.7544` Acc / `0.8433` ROC-AUC) alongside isolated `synthetic_250k.csv` summary.
  - **Reset to Default Confirmation:** Clicked `Reset to Default` -> `Yes, Reset` and confirmed clean restoration to `7,043` default records (`0` exceptions).

---

## 3. Measured Startup, Latency & Memory Benchmarks (Local Reference & Hosted Note)

Executed on `.\.venv\Scripts\python.exe` after Stage 2 optimization (plus live Streamlit browser checks):

| Workload Scenario | Duration | Process RSS / Peak Working Set | Batch Chunks |
|---|---|---|---|
| **Startup + Model Load (`best_churn_model.joblib`)** | `0.040 s` | Baseline + model | — |
| **Default Dataset Bundle (`7,043` records)** | `0.381 s` | **`214.50 MB`** RSS | `1` chunk |
| **Actual 70K CSV (`telco_churn_synthetic_70k_under_10mb.csv`, `9.25 MB`)** | `2.218 s` | **`277.49 MB`** RSS (`+33.65 MB` delta) | `3` chunks (`25,000`/chunk) |
| **Synthetic 250K CSV (`32.89 MB`) + Export Prep (Python layer)** | `8.246 s` scoring | **`388.07 MB`** RSS (`+82.55 MB` delta) | `10` chunks (`25,000`/chunk) |
| **Local Live Browser Session (`250K` active + UI state + export)** | `~8–10 s` | **`~702 MB`** server RSS (local Peak RSS measurement) | `10` chunks (`25,000`/chunk) |
| **Live Hosted Streamlit Cloud (`250K` single session)** | `~29.4 s` upload+val | Completed without restart *(container RSS not exposed)* | `10` chunks (`25,000`/chunk) |

---

## 4. Honest Streamlit Community Cloud Capacity Assessment (`~1 GB` Tier)

While both local testing and a single-user live test cleanly processed **`32.89 MB / 250,000` data records**:

- **Default (`7,043` rows) & Medium Batches (`up to ~70,000–100,000` rows):** Run reliably well within Streamlit Community Cloud's shared `~1 GB` baseline container RAM (`~215–380 MB` RSS locally), with fast startup and `< 2 KB` NumPy-binned Plotly charts.
- **Maximum Target (`250,000` rows / up to `50 MB` CSV):** Single-session `250K` succeeded on the live cloud app, but a single `250K` session consumes `~702 MB` working set including Streamlit session state and cached `~39.3 MB` download bytes.
- **Concurrency Limitation (Important):** Multiple concurrent users uploading `40–50 MB / 250K` CSVs simultaneously inside one shared `~1 GB` Community Cloud container can still exceed container RAM and trigger Streamlit Cloud's resource-limit restart.
- **Recommended Scaling Path:** Use Streamlit Community Cloud for `7K–70K` interactive analytics and individual demonstrations; for sustained multi-user `250K` concurrency, deploy the same repository to a `2 GB–4 GB` container (e.g., paid Streamlit tier or Cloud Run / Docker `2Gi`–`4Gi`).
