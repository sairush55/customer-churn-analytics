"""Reusable scikit-learn preprocessing pipeline for Telco Customer Churn.

Important:
This module builds an UNFITTED ColumnTransformer. It must NOT be fitted on the
full dataset; fit it only on the training split in the modeling stage to avoid
data leakage.
"""

from typing import Sequence
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import NotFittedError
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from src.schema import CATEGORICAL_FEATURES, NUMERICAL_FEATURES


def build_preprocessing_pipeline(
    numerical_features: Sequence[str] = NUMERICAL_FEATURES,
    categorical_features: Sequence[str] = CATEGORICAL_FEATURES,
) -> ColumnTransformer:
    """Build an unfitted ColumnTransformer for numeric and categorical features.

    Parameters
    ----------
    numerical_features:
        Column names for numerical features.
    categorical_features:
        Column names for categorical features.

    Returns
    -------
    ColumnTransformer
        Unfitted preprocessing transformer ready to be fitted on X_train later.
    """
    num_cols = list(numerical_features)
    cat_cols = list(categorical_features)

    # Check that the two feature lists do not overlap or end up completely empty
    overlap = set(num_cols).intersection(cat_cols)
    if overlap:
        raise ValueError(f"Columns cannot be both numerical and categorical: {sorted(overlap)}")
    if not num_cols and not cat_cols:
        raise ValueError("At least one numerical or categorical feature column is required.")

    # Pipeline for numerical columns: fill any missing values with the median, then scale
    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    # Pipeline for categorical columns: fill missing values with most frequent value, then one-hot encode
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    # Combine both pipelines into one ColumnTransformer (still unfitted to prevent data leakage)
    preprocessor = ColumnTransformer(
        transformers=[
            ("numerical", numerical_pipeline, num_cols),
            ("categorical", categorical_pipeline, cat_cols),
        ],
        remainder="drop",
    )

    return preprocessor


def is_pipeline_fitted(preprocessor: ColumnTransformer) -> bool:
    """Return True if the preprocessing pipeline has already been fitted."""
    try:
        check_is_fitted(preprocessor)
        return True
    except NotFittedError:
        return False
