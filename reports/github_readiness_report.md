# GitHub Readiness & Security Audit Report (Stage 2 & Stage 3)

## 1. Executive Summary

Repository cleanup, security scanning, `.gitignore` configuration, minimal production dependency isolation (`requirements.txt`), Git initialization, and initial push to GitHub (`https://github.com/sairush55/customer-churn-analytics`, **`Private`**, branch `main`, initial commit `3d77698`) are complete following explicit user approval.

---

## 2. Stage 2 — Code Quality & Security Audit Findings

### A. Static AST Code Quality Inspection (`27` Python Files)
- **Unused Imports Removed (3 found and cleaned):**
  - `app/views/batch_prediction.py`: removed unused `typing.List`.
  - `app/views/risk_segmentation.py`: removed unused `pandas as pd`.
  - `src/dataset_manager.py`: removed unused `ALL_FEATURE_COLUMNS`.
- **Dead Functions:** `0` dead functions detected across `src/` and `app/`.
- **Offline Plotting Decoupling (`src/evaluate.py`):** Moved `import matplotlib.pyplot as plt` and `import seaborn as sns` inside the three offline PNG chart functions so the runtime Streamlit application never requires heavy dev plotting libraries.
- **Logging & Safe Error Handling:** Configured structured `churn_analytics` Python logging across `src/inference.py`, `src/dataset_manager.py`, `app/streamlit_app.py`, `dataset_onboarding.py`, `batch_prediction.py`, `risk_segmentation.py`, and `single_prediction.py`. Unexpected exceptions log details server-side via `logger.exception()` and render safe, user-friendly alerts without exposing host directory trees or stack traces.
- **Hardcoded Local Paths:** Zero hardcoded `C:\` or `D:\` paths in `src/` or `app/`. Cleaned historical workspace label references in `reports/final_project_audit.md`.

### B. Security & Data Privacy Audit
- **Secrets / `.env` Check:** Zero `.env` files, API keys, OAuth tokens, passwords, or `.streamlit/secrets.toml` present anywhere in the project directory.
- **Untrusted Input & Deserialization Safety:** Only the trusted local model artifact (`models/best_churn_model.joblib`) is loaded via `joblib.load()` on startup. Uploaded customer files are strictly validated as `.csv` UTF-8 text within byte/row bounds (never `pickle`/`eval`/`exec`), and exported CSV strings are formula-escaped (`=`, `+`, `-`, `@`, `\t`, `\r`) via `sanitize_csv_export()`.
- **Customer PII Check:** Default dataset (`telco_customer_churn.csv` / `cleaned_data.csv`) is the public IBM Telco Customer Churn benchmark using anonymized IDs (`7590-VHVEG`).

---

## 3. Dependency Isolation Verification (`requirements.txt`)

- **Production (`requirements.txt`):** Pinned runtime dependencies matching the saved XGBoost/scikit-learn pipeline (`numpy==2.5.5`, `pandas==3.1.2`, `scikit-learn==1.8.0`, `scipy==1.18.1`, `xgboost==3.4.1`, `joblib==1.6.0`, `plotly==7.2.0`, `streamlit==1.68.0`).
- **Development (`requirements-dev.txt`):** Extends `-r requirements.txt` with `matplotlib`, `seaborn`, `nbformat`, `nbclient`, `ipykernel`, and `pytest`.
- **Isolated Clean-Environment Verification (`test_prod_venv`, deleted after check):**
  - Fresh Python `3.14.8` virtual environment installed ONLY `requirements.txt` (`41` resolved packages; `matplotlib`, `seaborn`, `pytest`, and `nbformat` confirmed **absent**, `INSTALL_EXIT:0`).
  - Smoke check passed (`PROD_SMOKE_OK: 7043 factors: 5 roc_points: 394`, `SMOKE_EXIT:0`), proving `app.streamlit_app`, model loading, default `7,043`-row scoring, TreeSHAP factors, and ROC computation all succeed with zero development dependencies.

---

## 4. `.gitignore` & Model Artifact Hosting Assessment

- **Defect Fixed in `.gitignore`:** Previously ignored `models/*.joblib` and `data/processed/*.csv`, which would have omitted files required for Streamlit Cloud startup. Updated `.gitignore` to track strictly the three required small public artifacts while ignoring `.venv/`, caches, `.env`, logs, temporary files, and arbitrary generated/exported CSVs:
  - `models/best_churn_model.joblib`: **`340,154` bytes (`0.33 MB`)** — tracks directly in Git without Git LFS (well under GitHub's `50 MB` warning and `100 MB` hard limit).
  - `data/processed/cleaned_data.csv`: **`901,471` bytes (`0.86 MB`)** — required default cohort & holdout permutation reference.
  - `data/raw/telco_customer_churn.csv`: **`977,501` bytes (`0.93 MB`)** — public raw benchmark CSV for full reproducibility.
- **No Files > 5 MB:** Confirmed zero tracked project files exceed `1 MB` (all PNG screenshots and notebooks are `< 400 KB`).

---

## 5. Git Status & Repository Publication Summary

- `git` (`2.54.0`) initialized the clean workspace on branch `main` (`70` tracked artifacts, `4.42 MB` total repository footprint, max file `954.6 KB`).
- **Initial Commit & Push Verified:** Root commit **`3d77698`** (`3d77698c9275542d116f55d81b457f0bcac4766d`) pushed to Private GitHub repository **`https://github.com/sairush55/customer-churn-analytics`** (`main -> origin/main`), with subsequent documentation sync after Stage 5 cloud testing.
