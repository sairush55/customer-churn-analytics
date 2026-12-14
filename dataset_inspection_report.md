# Telco Customer Churn - Dataset Inspection Report

- **Source file:** `data/raw/telco_customer_churn.csv`
- **Identifier column:** `customerID`
- **Target column:** `Churn`
- **Note:** This inspection is strictly read-only. No data was cleaned or modified.

## 1. Dataset Shape
- **Rows:** 7,043
- **Columns:** 21

## 2. Column Names, Roles, and Data Types
| # | Column Name | Role | Data Type |
|---:|---|---|---|
| 1 | `customerID` | Identifier | `str` |
| 2 | `gender` | Feature | `str` |
| 3 | `SeniorCitizen` | Feature | `int64` |
| 4 | `Partner` | Feature | `str` |
| 5 | `Dependents` | Feature | `str` |
| 6 | `tenure` | Feature | `int64` |
| 7 | `PhoneService` | Feature | `str` |
| 8 | `MultipleLines` | Feature | `str` |
| 9 | `InternetService` | Feature | `str` |
| 10 | `OnlineSecurity` | Feature | `str` |
| 11 | `OnlineBackup` | Feature | `str` |
| 12 | `DeviceProtection` | Feature | `str` |
| 13 | `TechSupport` | Feature | `str` |
| 14 | `StreamingTV` | Feature | `str` |
| 15 | `StreamingMovies` | Feature | `str` |
| 16 | `Contract` | Feature | `str` |
| 17 | `PaperlessBilling` | Feature | `str` |
| 18 | `PaymentMethod` | Feature | `str` |
| 19 | `MonthlyCharges` | Feature | `float64` |
| 20 | `TotalCharges` | Feature | `str` |
| 21 | `Churn` | Target | `str` |

## 3. Missing Values
| Column Name | Null (`NaN`) Count | Null (%) | Blank/Whitespace Strings |
|---|---:|---:|---:|
| `customerID` | 0 | 0.00% | 0 |
| `gender` | 0 | 0.00% | 0 |
| `SeniorCitizen` | 0 | 0.00% | 0 |
| `Partner` | 0 | 0.00% | 0 |
| `Dependents` | 0 | 0.00% | 0 |
| `tenure` | 0 | 0.00% | 0 |
| `PhoneService` | 0 | 0.00% | 0 |
| `MultipleLines` | 0 | 0.00% | 0 |
| `InternetService` | 0 | 0.00% | 0 |
| `OnlineSecurity` | 0 | 0.00% | 0 |
| `OnlineBackup` | 0 | 0.00% | 0 |
| `DeviceProtection` | 0 | 0.00% | 0 |
| `TechSupport` | 0 | 0.00% | 0 |
| `StreamingTV` | 0 | 0.00% | 0 |
| `StreamingMovies` | 0 | 0.00% | 0 |
| `Contract` | 0 | 0.00% | 0 |
| `PaperlessBilling` | 0 | 0.00% | 0 |
| `PaymentMethod` | 0 | 0.00% | 0 |
| `MonthlyCharges` | 0 | 0.00% | 0 |
| `TotalCharges` | 0 | 0.00% | 11 |
| `Churn` | 0 | 0.00% | 0 |

## 4. Duplicate Records
- **Exact duplicate rows:** 0
- **Duplicate `customerID` values:** 0
- **Unique `customerID` values:** 7,043

## 5. Categorical Columns & Unique Values
- **`customerID` (Identifier):** 7,043 unique values (individual IDs omitted)
- **`gender`** (2 unique): `Male` (3555), `Female` (3488)
- **`Partner`** (2 unique): `No` (3641), `Yes` (3402)
- **`Dependents`** (2 unique): `No` (4933), `Yes` (2110)
- **`PhoneService`** (2 unique): `Yes` (6361), `No` (682)
- **`MultipleLines`** (3 unique): `No` (3390), `Yes` (2971), `No phone service` (682)
- **`InternetService`** (3 unique): `Fiber optic` (3096), `DSL` (2421), `No` (1526)
- **`OnlineSecurity`** (3 unique): `No` (3498), `Yes` (2019), `No internet service` (1526)
- **`OnlineBackup`** (3 unique): `No` (3088), `Yes` (2429), `No internet service` (1526)
- **`DeviceProtection`** (3 unique): `No` (3095), `Yes` (2422), `No internet service` (1526)
- **`TechSupport`** (3 unique): `No` (3473), `Yes` (2044), `No internet service` (1526)
- **`StreamingTV`** (3 unique): `No` (2810), `Yes` (2707), `No internet service` (1526)
- **`StreamingMovies`** (3 unique): `No` (2785), `Yes` (2732), `No internet service` (1526)
- **`Contract`** (3 unique): `Month-to-month` (3875), `Two year` (1695), `One year` (1473)
- **`PaperlessBilling`** (2 unique): `Yes` (4171), `No` (2872)
- **`PaymentMethod`** (4 unique): `Electronic check` (2365), `Mailed check` (1612), `Bank transfer (automatic)` (1544), `Credit card (automatic)` (1522)
- **`TotalCharges`** (6,531 unique - showing top 10): `20.2`, ` `, `19.75`, `19.9`, `20.05`, `19.65`, `45.3`, `19.55`, `20.15`, `19.45`
- **`Churn`** (2 unique): `No` (5174), `Yes` (1869)

## 6. Target Column Distribution (`Churn`)
| `Churn` Value | Count | Percentage |
|---|---:|---:|
| `No` | 5,174 | 73.46% |
| `Yes` | 1,869 | 26.54% |

## 7. Numerical Column Summary Statistics
```text
                 count     mean      std    min   25%    50%    75%     max
SeniorCitizen   7043.0   0.1621   0.3686   0.00   0.0   0.00   0.00    1.00
tenure          7043.0  32.3711  24.5595   0.00   9.0  29.00  55.00   72.00
MonthlyCharges  7043.0  64.7617  30.0900  18.25  35.5  70.35  89.85  118.75
```
