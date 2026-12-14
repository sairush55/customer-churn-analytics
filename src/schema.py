"""Shared dataset schema constants for Telco Customer Churn."""

ID_COLUMN = "customerID"
TARGET_COLUMN = "Churn"
VALID_TARGET_VALUES = {"Yes", "No"}

# Numerical features after converting TotalCharges to numeric
NUMERICAL_FEATURES = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
]

# Categorical features included in model preprocessing
CATEGORICAL_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]
