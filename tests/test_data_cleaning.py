"""Tests for Phase 2 data cleaning, validation, and preprocessing pipeline."""

from pathlib import Path
import sys
import pandas as pd
import pytest

# Add the project root to sys.path so tests can import from src cleanly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_cleaning import (
    clean_total_charges,
    drop_identifier_column,
    run_cleaning_pipeline,
    separate_features_and_target,
    validate_cleaned_dataset,
)
from src.schema import CATEGORICAL_FEATURES, NUMERICAL_FEATURES


def _make_sample_telco_df() -> pd.DataFrame:
    """Create a small sample DataFrame matching the Telco schema."""
    return pd.DataFrame(
        [
            {
                "customerID": "0001-AAAA",
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 0,
                "PhoneService": "No",
                "MultipleLines": "No phone service",
                "InternetService": "DSL",
                "OnlineSecurity": "Yes",
                "OnlineBackup": "No",
                "DeviceProtection": "Yes",
                "TechSupport": "Yes",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Two year",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Bank transfer (automatic)",
                "MonthlyCharges": 52.55,
                "TotalCharges": " ",
                "Churn": "No",
            },
            {
                "customerID": "0002-BBBB",
                "gender": "Male",
                "SeniorCitizen": 0,
                "Partner": "No",
                "Dependents": "No",
                "tenure": 12,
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
                "MonthlyCharges": 89.10,
                "TotalCharges": "1069.20",
                "Churn": "Yes",
            },
            {
                "customerID": "0003-CCCC",
                "gender": "Female",
                "SeniorCitizen": 1,
                "Partner": "Yes",
                "Dependents": "Yes",
                "tenure": 24,
                "PhoneService": "Yes",
                "MultipleLines": "Yes",
                "InternetService": "No",
                "OnlineSecurity": "No internet service",
                "OnlineBackup": "No internet service",
                "DeviceProtection": "No internet service",
                "TechSupport": "No internet service",
                "StreamingTV": "No internet service",
                "StreamingMovies": "No internet service",
                "Contract": "One year",
                "PaperlessBilling": "No",
                "PaymentMethod": "Mailed check",
                "MonthlyCharges": 24.50,
                "TotalCharges": "588.00",
                "Churn": "No",
            },
        ]
    )


def test_clean_total_charges_replaces_only_zero_tenure_nans_with_zero() -> None:
    """Whitespace TotalCharges with tenure == 0 becomes 0.0 (not median-imputed)."""
    df = _make_sample_telco_df()
    # Add one row where TotalCharges is blank AND tenure > 0 to confirm we check tenure == 0
    extra_row = df.iloc[1].copy()
    extra_row["customerID"] = "0004-DDDD"
    extra_row["tenure"] = 5
    extra_row["TotalCharges"] = " "
    df_with_extra = pd.concat([df, pd.DataFrame([extra_row])], ignore_index=True)

    original_snapshot = df_with_extra.copy(deep=True)
    cleaned_df, summary = clean_total_charges(df_with_extra)

    # Original DataFrame must remain unmodified
    pd.testing.assert_frame_equal(df_with_extra, original_snapshot)

    assert pd.api.types.is_numeric_dtype(cleaned_df["TotalCharges"])
    assert summary["nan_after_coercion_count"] == 2
    assert summary["zero_tenure_nan_count"] == 1
    assert summary["all_nan_have_zero_tenure"] is False
    # tenure == 0 row gets 0.0, whereas tenure == 5 row stays NaN (not 0.0 and not median)
    assert cleaned_df.loc[0, "TotalCharges"] == 0.0
    assert pd.isna(cleaned_df.loc[3, "TotalCharges"])


def test_drop_identifier_and_separate_features_and_target() -> None:
    """customerID is dropped and X/y split leaves 19 features and Churn target."""
    df = _make_sample_telco_df()
    tc_cleaned, _ = clean_total_charges(df)
    no_id_df, dropped = drop_identifier_column(tc_cleaned)

    assert dropped == ["customerID"]
    assert "customerID" not in no_id_df.columns
    assert no_id_df.shape == (3, 20)

    X, y = separate_features_and_target(no_id_df)
    assert X.shape == (3, 19)
    assert y.shape == (3,)
    assert list(y) == ["No", "Yes", "No"]
    assert list(X.columns) == [c for c in df.columns if c not in {"customerID", "Churn"}]


def test_validation_checks_catch_missing_bad_target_and_row_mismatch() -> None:
    """Validation checks fail cleanly when invariants are violated."""
    raw_df = _make_sample_telco_df()
    tc_cleaned, _ = clean_total_charges(raw_df)
    cleaned_df, dropped = drop_identifier_column(tc_cleaned)

    # Valid case passes
    res = validate_cleaned_dataset(cleaned_df, raw_df.shape, dropped)
    assert res["all_passed"] is True

    # Missing value triggers ValueError
    with_null = cleaned_df.copy()
    with_null.loc[0, "TotalCharges"] = None
    with pytest.raises(ValueError):
        validate_cleaned_dataset(with_null, raw_df.shape, dropped)

    # Unexpected target value triggers ValueError
    bad_target = cleaned_df.copy()
    bad_target.loc[0, "Churn"] = "Maybe"
    with pytest.raises(ValueError):
        validate_cleaned_dataset(bad_target, raw_df.shape, dropped)

    # Row count mismatch triggers ValueError
    fewer_rows = cleaned_df.iloc[:2].copy()
    with pytest.raises(ValueError):
        validate_cleaned_dataset(fewer_rows, raw_df.shape, dropped)


def test_preprocessing_pipeline_structure_unfitted_and_handles_unknown_categories() -> None:
    """Preprocessing pipeline is unfitted by default and safely transforms train/test splits."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from src.preprocessing import build_preprocessing_pipeline, is_pipeline_fitted

    preprocessor = build_preprocessing_pipeline()

    assert isinstance(preprocessor, ColumnTransformer)
    assert is_pipeline_fitted(preprocessor) is False

    # Inspect transformers inside ColumnTransformer
    transformers_by_name = {name: (trans, cols) for name, trans, cols in preprocessor.transformers}
    num_pipe, num_cols = transformers_by_name["numerical"]
    cat_pipe, cat_cols = transformers_by_name["categorical"]

    assert num_cols == NUMERICAL_FEATURES
    assert cat_cols == CATEGORICAL_FEATURES
    assert isinstance(num_pipe, Pipeline)
    assert isinstance(num_pipe.named_steps["imputer"], SimpleImputer)
    assert isinstance(num_pipe.named_steps["scaler"], StandardScaler)
    assert isinstance(cat_pipe, Pipeline)
    assert isinstance(cat_pipe.named_steps["imputer"], SimpleImputer)
    assert isinstance(cat_pipe.named_steps["encoder"], OneHotEncoder)
    assert cat_pipe.named_steps["encoder"].handle_unknown == "ignore"

    # Fit ONLY on a small training split and transform a test row with an unseen category
    df = _make_sample_telco_df()
    tc_cleaned, _ = clean_total_charges(df)
    cleaned_df, _ = drop_identifier_column(tc_cleaned)
    X, _ = separate_features_and_target(cleaned_df)

    X_train = X.iloc[:2].copy()
    X_test = X.iloc[2:].copy()
    X_test.loc[X_test.index[0], "PaymentMethod"] = "Crypto wallet"  # Unseen category

    X_train_tx = preprocessor.fit_transform(X_train)
    X_test_tx = preprocessor.transform(X_test)

    assert is_pipeline_fitted(preprocessor) is True
    assert X_train_tx.shape[0] == 2
    assert X_test_tx.shape[0] == 1
    assert X_train_tx.shape[1] == X_test_tx.shape[1]


def test_run_cleaning_pipeline_end_to_end_on_temp_paths(tmp_path: Path) -> None:
    """End-to-end pipeline writes cleaned CSV and report while leaving raw CSV untouched."""
    raw_df = _make_sample_telco_df()
    raw_csv = tmp_path / "data" / "raw" / "telco_customer_churn.csv"
    cleaned_csv = tmp_path / "data" / "processed" / "cleaned_data.csv"
    report_md = tmp_path / "data_cleaning_report.md"

    raw_csv.parent.mkdir(parents=True)
    raw_df.to_csv(raw_csv, index=False)
    raw_bytes_before = raw_csv.read_bytes()

    summary = run_cleaning_pipeline(
        raw_path=raw_csv,
        cleaned_path=cleaned_csv,
        report_path=report_md,
    )

    assert raw_csv.read_bytes() == raw_bytes_before
    assert cleaned_csv.is_file()
    assert report_md.is_file()
    assert summary["pipeline_fitted"] is not True
    assert summary["original_shape"] == (3, 21)
    assert summary["final_shape"] == (3, 20)
    assert summary["x_shape"] == (3, 19)
    assert summary["y_shape"] == (3,)
    assert summary["validation"]["all_passed"] is True

    saved_df = pd.read_csv(cleaned_csv)
    assert saved_df.shape == (3, 20)
    assert saved_df.isna().sum().sum() == 0
    assert saved_df.loc[0, "TotalCharges"] == 0.0
