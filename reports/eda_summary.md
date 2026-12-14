# Telco Customer Churn - Exploratory Data Analysis (EDA) Summary

- **Source dataset:** `data/processed/cleaned_data.csv` (read-only; unmodified)
- **Notebook:** `notebooks/01_exploratory_data_analysis.ipynb`
- **Dataset shape:** 7,043 rows x 20 columns (19 features + 1 target `Churn`)
- **Missing values:** 0
- **Scope note:** No machine learning models were trained during Phase 3.1. Patterns below reflect observed associations in the dataset and do not imply causation.

## 1. Overall Churn Distribution & Class Imbalance
- **`No` (Retained):** 5,174 customers (73.46%)
- **`Yes` (Churned):** 1,869 customers (26.54%)
- **Imbalance ratio (`No : Yes`):** 2.77 : 1
- **Why stratified splitting is important:** Because churned customers make up roughly one-quarter (26.54%) of the dataset, using `train_test_split(..., stratify=y)` in Phase 3 ensures that both training and testing sets keep the exact same 73.46% / 26.54% class balance. Model evaluation should also prioritize recall, precision, F1-score, and ROC-AUC rather than accuracy alone.
- **Chart:** `screenshots/eda/01_overall_churn_distribution.png`

## 2. Churn by Contract Type
| Contract | No | Yes | Total | Churn (%) | No Churn (%) |
|---|---:|---:|---:|---:|---:|
| `Month-to-month` | 2,220 | 1,655 | 3,875 | 42.71 | 57.29 |
| `One year` | 1,307 | 166 | 1,473 | 11.27 | 88.73 |
| `Two year` | 1,647 | 48 | 1,695 | 2.83 | 97.17 |

- **Key observation:** `Month-to-month` contracts show a 42.71% churn rate (1,655 of 3,875), compared with 11.27% for `One year` and 2.83% for `Two year` contracts.
- **Chart:** `screenshots/eda/02_churn_by_contract_type.png`

## 3. Monthly Charges by Churn
- **Retained (`No`):** mean **$61.27**, median **$64.43** (IQR: $25.10 to $88.40)
- **Churned (`Yes`):** mean **$74.44**, median **$79.65** (IQR: $56.15 to $94.20)
- **Key observation:** Higher monthly charges are associated with higher churn in this dataset, while lower-charge customers ($19-$26/month) are predominantly retained.
- **Chart:** `screenshots/eda/03_monthly_charges_by_churn.png`

## 4. Tenure by Churn
- **Retained (`No`):** mean **37.57 months**, median **38 months** (IQR: 15 to 61)
- **Churned (`Yes`):** mean **17.98 months**, median **10 months** (IQR: 2 to 29)

| Tenure Band | No | Yes | Total | Churn (%) |
|---|---:|---:|---:|---:|
| `0-12 months` | 1,149 | 1,037 | 2,186 | 47.44 |
| `13-24 months` | 730 | 294 | 1,024 | 28.71 |
| `25-48 months` | 1,269 | 325 | 1,594 | 20.39 |
| `49-72 months` | 2,026 | 213 | 2,239 | 9.51 |

- **Key observation:** Customers in their first 12 months show a 47.44% churn rate (1,037 / 2,186), whereas customers at 49-72 months show a 9.51% churn rate (213 / 2,239).
- **Chart:** `screenshots/eda/04_tenure_by_churn.png`

## 5. Churn by Payment Method
| PaymentMethod | No | Yes | Total | Churn (%) | No Churn (%) |
|---|---:|---:|---:|---:|---:|
| `Electronic check` | 1,294 | 1,071 | 2,365 | 45.29 | 54.71 |
| `Mailed check` | 1,304 | 308 | 1,612 | 19.11 | 80.89 |
| `Bank transfer (automatic)` | 1,286 | 258 | 1,544 | 16.71 | 83.29 |
| `Credit card (automatic)` | 1,290 | 232 | 1,522 | 15.24 | 84.76 |

- **Key observation:** `Electronic check` customers have a 45.29% churn rate (1,071 of 2,365), more than double the rate observed for automatic bank transfers (16.71%), automatic credit cards (15.24%), or mailed checks (19.11%).
- **Chart:** `screenshots/eda/05_churn_by_payment_method.png`

## 6. Numerical Feature Correlations
| Feature 1 | Feature 2 | Pearson r |
|---|---|---:|
| `tenure` | `TotalCharges` | 0.8262 |
| `MonthlyCharges` | `TotalCharges` | 0.6512 |
| `tenure` | `MonthlyCharges` | 0.2479 |
| `SeniorCitizen` | `MonthlyCharges` | 0.2202 |
| `SeniorCitizen` | `TotalCharges` | 0.1030 |
| `SeniorCitizen` | `tenure` | 0.0166 |

- **Key observation:** `tenure` and `TotalCharges` are strongly correlated (`r = 0.8262`), and `MonthlyCharges` and `TotalCharges` are moderately-to-strongly correlated (`r = 0.6512`).
- **Chart:** `screenshots/eda/06_numerical_correlation_heatmap.png`

## 7. Additional Notable Categorical Patterns
- **`InternetService`:** Highest churn in `Fiber optic` (41.89%, 1,297 / 3,096); lowest in `No` (7.40%, 113 / 1,526).
- **`OnlineSecurity`:** Highest churn in `No` (41.77%, 1,461 / 3,498); lowest in `No internet service` (7.40%, 113 / 1,526).
- **`TechSupport`:** Highest churn in `No` (41.64%, 1,446 / 3,473); lowest in `No internet service` (7.40%, 113 / 1,526).
- **`PaperlessBilling`:** Highest churn in `Yes` (33.57%, 1,400 / 4,171); lowest in `No` (16.33%, 469 / 2,872).
- **`SeniorCitizen`:** Highest churn in `1` (41.68%, 476 / 1,142); lowest in `0` (23.61%, 1,393 / 5,901).
- **`Partner`:** Highest churn in `No` (32.96%, 1,200 / 3,641); lowest in `Yes` (19.66%, 669 / 3,402).
- **`Dependents`:** Highest churn in `No` (31.28%, 1,543 / 4,933); lowest in `Yes` (15.45%, 326 / 2,110).

## 8. Saved Visual Outputs
- `screenshots/eda/01_overall_churn_distribution.png`
- `screenshots/eda/02_churn_by_contract_type.png`
- `screenshots/eda/03_monthly_charges_by_churn.png`
- `screenshots/eda/04_tenure_by_churn.png`
- `screenshots/eda/05_churn_by_payment_method.png`
- `screenshots/eda/06_numerical_correlation_heatmap.png`
