# Telco Customer Churn - Data Cleaning & Preprocessing Report

- **Raw source file (unmodified):** `data/raw/telco_customer_churn.csv`
- **Cleaned output file:** `data/processed/cleaned_data.csv`
- **Note:** No machine learning model was trained, and preprocessing transformers were kept unfitted to prevent data leakage.

## 1. Original Dataset Shape
- **Rows:** 7,043
- **Columns:** 21

## 2. Missing-Value Handling (`TotalCharges`)
- **Whitespace-only strings before conversion:** 11
- **Method used:** `pd.to_numeric(df['TotalCharges'], errors='coerce')`
- **Rows where `TotalCharges` became `NaN`:** 11
- **`tenure` distribution on those `NaN` rows:** `{0: 11}`
- **Confirmed all `NaN` rows have `tenure == 0`:** `True` (11 of 11 rows)
- **Affected row indices:** `[488, 753, 936, 1082, 1340, 3331, 3826, 4380, 5218, 6670, 6754]`
- **Affected `customerID` values:** `4472-LVYGI, 3115-CZMZD, 5709-LVOEQ, 4367-NUYAO, 1371-DWPAZ, 7644-OMVMY, 3213-VVOLG, 2520-SGTTA, 2923-ARZLG, 4075-WKNIU, 2775-SEFEE`
- **Action taken:** Replaced `TotalCharges` with `0.0` for all 11 `tenure == 0` rows (median imputation was NOT used for these rows).
- **Remaining `NaN` values in `TotalCharges`:** 0

## 3. Data Type Conversions
| Column | Original Type | Converted Type | Conversion Method |
|---|---|---|---|
| `TotalCharges` | `str` | `float64` | `pd.to_numeric(..., errors="coerce")` + `0.0` for `tenure == 0` |

## 4. Dropped Columns
| Column | Reason |
|---|---|
| `customerID` | Unique customer identifier; excluded from model features |

## 5. Final Dataset & Feature Split Shapes
- **Cleaned dataset (`cleaned_data.csv`) shape:** 7,043 rows x 20 columns
- **Features (`X`) shape:** 7,043 rows x 19 columns
- **Target (`y`, `Churn`) shape:** (7,043,)
- **Numerical features (4):** `SeniorCitizen, tenure, MonthlyCharges, TotalCharges`
- **Categorical features (15):** `gender, Partner, Dependents, PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies, Contract, PaperlessBilling, PaymentMethod`

## 6. Reusable Preprocessing Pipeline (Unfitted)
- **Transformer type:** `sklearn.compose.ColumnTransformer`
- **Numerical pipeline:** `SimpleImputer(strategy="median")` -> `StandardScaler()`
- **Categorical pipeline:** `SimpleImputer(strategy="most_frequent")` -> `OneHotEncoder(handle_unknown="ignore")`
- **Pipeline built in current environment?** `True`
- **Fitted on full dataset?** `False` (must remain `False` until training split)

## 7. Validation Results
| Check | Status | Details |
|---|---|---|
| Missing values | PASS | Total missing values in cleaned dataset: 0 |
| Target values (`Churn`) | PASS | Nulls: 0; Values: ['No', 'Yes']; Counts: {'No': 5174, 'Yes': 1869} |
| Data types & schema | PASS | `TotalCharges` dtype: `float64`; `customerID` removed: `True`; 4 numerical + 15 categorical features valid |
| Row & column counts | PASS | Original `7,043 x 21` -> Final `7,043 x 20` |
| Leakage prevention | PASS | Preprocessing `ColumnTransformer` unfitted: `True` |
