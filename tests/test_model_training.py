"""Tests for Phase 3.2 model loading, predictions, probabilities, and leakage guards."""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from src.data_cleaning import get_cleaned_data_path
from src.evaluate import select_best_model
from src.preprocessing import is_pipeline_fitted
from src.train import create_full_pipeline, prepare_train_test_split


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "best_churn_model.joblib"
METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"
COMPARISON_CSV_PATH = PROJECT_ROOT / "reports" / "model_comparison.csv"
CV_CSV_PATH = PROJECT_ROOT / "reports" / "imbalance_cv_comparison.csv"
EVAL_REPORT_PATH = PROJECT_ROOT / "reports" / "model_evaluation_report.md"
MODELING_CHARTS_DIR = PROJECT_ROOT / "screenshots" / "modeling"


def test_stratified_split_is_reproducible_and_preserves_ratio() -> None:
    """80:20 stratified split with random_state=42 should be deterministic and balanced."""
    df = pd.read_csv(get_cleaned_data_path(PROJECT_ROOT))
    X_train_1, X_test_1, y_train_1, y_test_1 = prepare_train_test_split(df)
    X_train_2, X_test_2, y_train_2, y_test_2 = prepare_train_test_split(df)

    assert len(X_train_1) == 5634
    assert len(X_test_1) == 1409
    assert X_train_1.shape[1] == 19
    assert set(X_train_1.index).isdisjoint(set(X_test_1.index))

    pd.testing.assert_index_equal(X_train_1.index, X_train_2.index)
    pd.testing.assert_index_equal(X_test_1.index, X_test_2.index)
    assert abs(y_train_1.mean() - y_test_1.mean()) < 0.002


def test_pipeline_prevents_leakage_by_fitting_only_on_train() -> None:
    """Scaler statistics inside the fitted pipeline must come strictly from X_train."""
    from sklearn.linear_model import LogisticRegression

    df = pd.read_csv(get_cleaned_data_path(PROJECT_ROOT))
    X_train, X_test, y_train, _ = prepare_train_test_split(df)

    pipe = create_full_pipeline(LogisticRegression(max_iter=1000, random_state=42))
    assert is_pipeline_fitted(pipe.named_steps["preprocessor"]) is False

    pipe.fit(X_train, y_train)
    assert is_pipeline_fitted(pipe.named_steps["preprocessor"]) is True

    num_scaler = (
        pipe.named_steps["preprocessor"]
        .named_transformers_["numerical"]
        .named_steps["scaler"]
    )
    # Index 1 in NUMERICAL_FEATURES is 'tenure'
    train_tenure_mean = float(X_train["tenure"].mean())
    full_tenure_mean = float(pd.concat([X_train, X_test])["tenure"].mean())
    assert np.isclose(num_scaler.mean_[1], train_tenure_mean, atol=1e-6)
    assert not np.isclose(num_scaler.mean_[1], full_tenure_mean, atol=1e-4)


def test_select_best_model_prioritizes_recall_with_quality_guard() -> None:
    """Selection should prefer high churn recall while filtering out poor precision/F1."""
    sample_results = pd.DataFrame(
        [
            {"model_name": "Trivial", "accuracy": 0.30, "precision": 0.27, "recall": 1.00, "f1_score": 0.42, "roc_auc": 0.50},
            {"model_name": "BalancedA", "accuracy": 0.75, "precision": 0.52, "recall": 0.79, "f1_score": 0.63, "roc_auc": 0.84},
            {"model_name": "BaselineB", "accuracy": 0.80, "precision": 0.66, "recall": 0.54, "f1_score": 0.59, "roc_auc": 0.84},
        ]
    )
    best_row, _ = select_best_model(sample_results)
    assert best_row["model_name"] == "BalancedA"


def test_saved_model_loads_and_outputs_valid_predictions_and_probabilities() -> None:
    """Saved joblib pipeline should load cleanly and predict valid labels and probabilities."""
    assert MODEL_PATH.is_file(), f"Missing saved model: {MODEL_PATH}"
    assert METADATA_PATH.is_file(), f"Missing model metadata: {METADATA_PATH}"

    model = joblib.load(MODEL_PATH)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))

    # Two realistic sample customers + one row containing an unseen categorical value
    sample_inputs = pd.DataFrame(
        [
            {
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "No",
                "Dependents": "No",
                "tenure": 1,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "Yes",
                "StreamingMovies": "Yes",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 95.0,
                "TotalCharges": 95.0,
            },
            {
                "gender": "Male",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "Yes",
                "tenure": 65,
                "PhoneService": "Yes",
                "MultipleLines": "Yes",
                "InternetService": "DSL",
                "OnlineSecurity": "Yes",
                "OnlineBackup": "Yes",
                "DeviceProtection": "Yes",
                "TechSupport": "Yes",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Two year",
                "PaperlessBilling": "No",
                "PaymentMethod": "Bank transfer (automatic)",
                "MonthlyCharges": 55.0,
                "TotalCharges": 3575.0,
            },
            {
                "gender": "Female",
                "SeniorCitizen": 1,
                "Partner": "No",
                "Dependents": "No",
                "tenure": 4,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Crypto wallet",  # Unseen category test
                "MonthlyCharges": 75.0,
                "TotalCharges": 300.0,
            },
        ]
    )[metadata["feature_columns"]]

    preds = model.predict(sample_inputs)
    probs = model.predict_proba(sample_inputs)

    assert preds.shape == (3,)
    assert set(np.unique(preds)).issubset({0, 1})
    assert probs.shape == (3, 2)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)
    # High-risk new month-to-month fiber customer should have higher churn probability than loyal 2-year customer
    assert probs[0, 1] > probs[1, 1]


def test_model_evaluation_reports_and_charts_exist() -> None:
    """All Phase 3.2 reports, CSVs, and PNG visualizations should exist and be non-empty."""
    assert COMPARISON_CSV_PATH.is_file()
    assert CV_CSV_PATH.is_file()
    assert EVAL_REPORT_PATH.is_file()

    comp_df = pd.read_csv(COMPARISON_CSV_PATH)
    assert len(comp_df) >= 4
    assert {"model_name", "accuracy", "precision", "recall", "f1_score", "roc_auc"}.issubset(
        comp_df.columns
    )

    png_sig = b"\x89PNG\r\n\x1a\n"
    for chart_name in [
        "01_model_comparison.png",
        "02_roc_curves.png",
        "03_confusion_matrices.png",
    ]:
        chart_path = MODELING_CHARTS_DIR / chart_name
        assert chart_path.is_file(), f"Missing modeling chart: {chart_path}"
        data = chart_path.read_bytes()
        assert len(data) > 10_000
        assert data.startswith(png_sig)
