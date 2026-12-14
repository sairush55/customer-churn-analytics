# Telco Customer Churn - Model Training & Evaluation Report

## 1. Data Split & Leakage Prevention
- **Source dataset:** `data/processed/cleaned_data.csv` (read-only; unmodified)
- **Total samples:** 7,043 (19 input features + 1 binary target `Churn`)
- **Train split (80%, stratified, `random_state=42`):** 5,634 rows (`Yes`: 1,495 / 26.54%, `No`: 4,139)
- **Test split (20%, stratified, `random_state=42`):** 1,409 rows (`Yes`: 374 / 26.54%, `No`: 1,035)
- **Training-only class weight ratio (`No / Yes`):** 2.7686
- **Leakage safeguards:** Each model wraps an unfitted `ColumnTransformer` (`src/preprocessing.py`) inside a `scikit-learn` `Pipeline` fitted strictly on `X_train`. `X_test` was never used to fit preprocessing or tune hyperparameters.
- **XGBoost compatibility check:** Available and trained

## 2. Class Imbalance Comparison (5-Fold Stratified CV on `X_train` Only)
Before touching the holdout test set, we compared unweighted baselines, class weighting (`class_weight='balanced'` / `scale_pos_weight`), and training-fold random oversampling inside 5-fold Stratified CV on `X_train`:

| model_family | imbalance_strategy | cv_accuracy | cv_precision | cv_recall | cv_f1_score | cv_roc_auc |
|---|---|---:|---:|---:|---:|---:|
| Logistic Regression | Baseline (Unweighted) | 0.8021 | 0.6529 | 0.5431 | 0.5923 | 0.8462 |
| Logistic Regression | Class-Weighted | 0.7485 | 0.5169 | 0.8013 | 0.6283 | 0.8460 |
| Logistic Regression | Oversampled (Train Fold) | 0.7471 | 0.5151 | 0.7987 | 0.6261 | 0.8455 |
| Random Forest | Baseline (Unweighted) | 0.8049 | 0.6750 | 0.5130 | 0.5826 | 0.8465 |
| Random Forest | Class-Weighted | 0.7712 | 0.5518 | 0.7378 | 0.6311 | 0.8453 |
| Random Forest | Oversampled (Train Fold) | 0.7684 | 0.5472 | 0.7391 | 0.6286 | 0.8433 |
| XGBoost | Baseline (Unweighted) | 0.8021 | 0.6623 | 0.5211 | 0.5828 | 0.8465 |
| XGBoost | Class-Weighted | 0.7574 | 0.5289 | 0.7853 | 0.6319 | 0.8473 |
| XGBoost | Oversampled (Train Fold) | 0.7602 | 0.5341 | 0.7579 | 0.6265 | 0.8448 |

- **Takeaway:** Class weighting produces nearly identical recall and F1/ROC-AUC gains as training-fold oversampling without duplicating training records or inflating training size, so class-weighted models are included directly in the test-set comparison.

## 3. Holdout Test-Set Model Comparison
All candidate pipelines were trained on the full `X_train` split and evaluated once on the held-out `X_test` split (ordered by Churn Recall, then F1-Score and ROC-AUC):

| model_name | accuracy | precision | recall | f1_score | roc_auc | tn | fp | fn | tp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| XGBoost (Class-Weighted) | 0.7544 | 0.5248 | 0.7914 | 0.6311 | 0.8433 | 767 | 268 | 78 | 296 |
| Logistic Regression (Class-Weighted) | 0.7381 | 0.5043 | 0.7834 | 0.6136 | 0.8416 | 747 | 288 | 81 | 293 |
| Random Forest (Class-Weighted) | 0.7686 | 0.5467 | 0.7513 | 0.6329 | 0.8416 | 802 | 233 | 93 | 281 |
| Logistic Regression (Baseline) | 0.8055 | 0.6572 | 0.5588 | 0.6040 | 0.8421 | 926 | 109 | 165 | 209 |
| XGBoost (Baseline) | 0.8027 | 0.6611 | 0.5267 | 0.5863 | 0.8436 | 934 | 101 | 177 | 197 |
| Random Forest (Baseline) | 0.8013 | 0.6643 | 0.5080 | 0.5758 | 0.8416 | 939 | 96 | 184 | 190 |

## 4. Selected Best Model
- **Best model:** **XGBoost (Class-Weighted)**
- **Selection rule:** Filtered candidates with precision >= 0.45 and F1 >= 0.55, then selected the highest churn recall (with F1-score and ROC-AUC as tie-breakers).
- **Test Accuracy:** 0.7544
- **Test Precision (Churn = Yes):** 0.5248
- **Test Recall (Churn = Yes):** 0.7914
- **Test F1-Score:** 0.6311
- **Test ROC-AUC:** 0.8433
- **Test Confusion Matrix Counts:** TN=767, FP=268, FN=78, TP=296

## 5. Saved Artifacts & Visualizations
- **Fitted preprocessing + model pipeline:** `models/best_churn_model.joblib`
- **Model metadata:** `models/model_metadata.json`
- **Comparison table CSV:** `reports/model_comparison.csv`
- **Train-CV imbalance CSV:** `reports/imbalance_cv_comparison.csv`
- **Model comparison chart:** `screenshots/modeling/01_model_comparison.png`
- **ROC curves chart:** `screenshots/modeling/02_roc_curves.png`
- **Confusion matrices chart:** `screenshots/modeling/03_confusion_matrices.png`
