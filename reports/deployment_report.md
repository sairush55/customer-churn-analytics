# Stage 4 Deployment Readiness & Capacity Report (Streamlit Community Cloud)

## 1. Deployment Configuration Summary

| Setting / Artifact | Configured Value | Status |
|---|---|---|
| **Preferred Target** | Streamlit Community Cloud (`https://share.streamlit.io/`) | Pending User Push & Deploy Approval |
| **Main Entrypoint** | `app/streamlit_app.py` | Verified (portable `Path` resolution) |
| **Dependency Manifest** | `requirements.txt` (41 clean runtime packages) | Verified in clean venv (`INSTALL_EXIT:0`, `SMOKE_EXIT:0`) |
| **Streamlit Config** | `.streamlit/config.toml` (`[server] maxUploadSize = 50` + Noir & Gold theme) | Verified |
| **Model & Pipeline Artifact** | `models/best_churn_model.joblib` (`332 KB`, `XGBoost (Class-Weighted)`) | Untouched; verified via SHA-256 |
| **Default Dataset Artifact** | `data/processed/cleaned_data.csv` (`880 KB`, `7,043 × 20`) | Untouched; verified via SHA-256 |
| **Upload Limits Preserved** | `50 MB` max file size / `250,000` data records (excluding header) | Verified across `pytest` & live browser |
| **Python Version Note** | Local runtime Python `3.14.8` (`scikit-learn==1.8.0`, `xgboost==3.4.1`) | Select newest supported Python in `share.streamlit.io` **Advanced settings** (`3.12`/`3.13`/`3.14`) |

---

## 2. Measured Startup, Latency & Memory Benchmarks

Executed on `.\.venv\Scripts\python.exe` after Stage 2 optimization (plus live Streamlit browser check on port `8502`):

| Workload Scenario | Duration | Process RSS / Peak Working Set | Batch Chunks |
|---|---|---|---|
| **Startup + Model Load (`best_churn_model.joblib`)** | `0.040 s` | Baseline + model | — |
| **Default Dataset Bundle (`7,043` records)** | `0.381 s` | **`214.50 MB`** RSS | `1` chunk |
| **Actual 70K CSV (`telco_churn_synthetic_70k_under_10mb.csv`, `9.25 MB`)** | `2.218 s` | **`277.49 MB`** RSS (`+33.65 MB` delta) | `3` chunks (`25,000`/chunk) |
| **Synthetic 250K CSV (`32.89 MB`) + `39.55 MB` Export Prep (Python layer)** | `8.246 s` scoring | **`388.07 MB`** RSS (`+82.55 MB` delta) | `10` chunks (`25,000`/chunk) |
| **Live Browser Streamlit Session (`250K` active + UI state + export)** | `~8–10 s` | **`~702 MB`** server RSS (pre-Stage-2 live observation) | `10` chunks (`25,000`/chunk) |

---

## 3. Honest Streamlit Community Cloud Capacity Assessment (`~1 GB` Tier)

While the application enforces and verifies **`50 MB`** and **`250,000` data records** without truncation:

- **Default (`7,043` rows) & Medium Batches (`up to ~70,000–100,000` rows):** Run reliably well within Streamlit Community Cloud's baseline `~1 GB` container RAM (`~215–380 MB` RSS), with fast startup (`< 1s` model + default load) and `< 2 KB` NumPy-binned Plotly charts.
- **Maximum Target (`250,000` rows / `50 MB` CSV):** A single `250K` user session reaches `~388 MB` in Python scoring plus Streamlit server/session buffers (`~702 MB` peak live browser RSS) and caches a `~39.5 MB` downloadable CSV byte buffer. On Streamlit Community Cloud's shared `~1 GB` free tier:
  - A **single active session** sits near the lower dynamic ceiling (`~690 MB–1 GB`).
  - **Multiple concurrent sessions** uploading `40–50 MB / 250K` CSVs simultaneously will likely exceed the `1 GB` container memory allowance and trigger Streamlit Cloud's resource-limit restart (*"This app has gone over its resource limits"*).
- **Recommended Safe Production Solutions (without lowering app limits):**
  1. **Streamlit Community Cloud (`1 GB` Free Tier):** Best suited for demo, executive `7K` dashboard analytics, and individual/medium CSV batches (`≤ 70K–100K` rows).
  2. **High-Concurrency `250K` Production Deployment:** Host the identical repository + Dockerfile on a `2 GB–4 GB` RAM instance (e.g., Google Cloud Run `2Gi`/`4Gi`, Render Standard, or paid Streamlit tier) where chunked scoring (`25,000` rows/chunk) handles concurrent `250K` requests comfortably.

---

## 4. Stage 4 & Stage 5 Rollout Checklist (Awaiting User Approval)

Once you approve repository visibility (`Public` or `Private`) and GitHub push:
1. Finalize initial commit on `main` and push to GitHub (`git remote add origin ... && git push -u origin main`).
2. Connect repository on **https://share.streamlit.io/** (`Branch: main`, `Main file path: app/streamlit_app.py`, `Advanced settings -> Python version: 3.12+` matching wheel availability; no secrets required).
3. Run **Stage 5 Production Acceptance Testing** directly against the deployed public `.streamlit.app` URL (startup, Business Dashboard, Single Prediction, Batch export, Risk Segmentation, Model Insights, CSV upload validation, reset confirmation, responsive check, and observed hosted memory behavior).
