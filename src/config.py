
"""Centralized configuration and schema definitions for the churn prediction system."""

from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

# Dataset information
KAGGLE_DATASET_URL = (
    "https://www.kaggle.com/datasets/blastchar/telco-customer-churn"
)
KAGGLE_DATASET_SLUG = "blastchar/telco-customer-churn"

PRIMARY_DATASET_FILENAME = "WA_Fn-UseC_-Telco-Customer-Churn.csv"
FALLBACK_DATASET_FILENAME = "dataset.csv"

RAW_DATASET_CANDIDATES = (
    PRIMARY_DATASET_FILENAME,
    FALLBACK_DATASET_FILENAME,
)

# Saved artifact paths
MODEL_PATH = MODELS_DIR / "churn_model.joblib"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"
EVALUATION_REPORT_PATH = REPORTS_DIR / "evaluation_report.json"

# Dataset schema
ID_COLUMN = "customerID"
TARGET_COLUMN = "Churn"
TARGET_MAPPING = {"No": 0, "Yes": 1}

EXPECTED_COLUMNS = (
    "customerID",
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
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
    "MonthlyCharges",
    "TotalCharges",
    "Churn",
)

CONTINUOUS_NUMERIC_COLUMNS = (
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
)

BINARY_NUMERIC_COLUMNS = ("SeniorCitizen",)

NUMERIC_COLUMNS = BINARY_NUMERIC_COLUMNS + CONTINUOUS_NUMERIC_COLUMNS

CATEGORICAL_COLUMNS = (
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
)

FEATURE_COLUMNS = tuple(
    column
    for column in EXPECTED_COLUMNS
    if column not in (ID_COLUMN, TARGET_COLUMN)
)

EXPECTED_CATEGORICAL_VALUES = {
    "gender": frozenset({"Female", "Male"}),
    "Partner": frozenset({"Yes", "No"}),
    "Dependents": frozenset({"Yes", "No"}),
    "PhoneService": frozenset({"Yes", "No"}),
    "MultipleLines": frozenset(
        {"Yes", "No", "No phone service"}
    ),
    "InternetService": frozenset(
        {"DSL", "Fiber optic", "No"}
    ),
    "OnlineSecurity": frozenset(
        {"Yes", "No", "No internet service"}
    ),
    "OnlineBackup": frozenset(
        {"Yes", "No", "No internet service"}
    ),
    "DeviceProtection": frozenset(
        {"Yes", "No", "No internet service"}
    ),
    "TechSupport": frozenset(
        {"Yes", "No", "No internet service"}
    ),
    "StreamingTV": frozenset(
        {"Yes", "No", "No internet service"}
    ),
    "StreamingMovies": frozenset(
        {"Yes", "No", "No internet service"}
    ),
    "Contract": frozenset(
        {"Month-to-month", "One year", "Two year"}
    ),
    "PaperlessBilling": frozenset({"Yes", "No"}),
    "PaymentMethod": frozenset(
        {
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        }
    ),
}

EXPECTED_TARGET_VALUES = frozenset({"Yes", "No"})
EXPECTED_MIN_ROWS = 5000

# Modeling configuration
RANDOM_STATE = 42
TEST_SIZE = 0.20
VALIDATION_SIZE = 0.20
CV_FOLDS = 5

# Churn risk thresholds
RISK_THRESHOLDS = {
    "low_max": 0.35,
    "medium_max": 0.65,
}


def create_project_directories():
    """Create required directories if they do not already exist."""
    directories = (
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        MODELS_DIR,
        REPORTS_DIR,
        FIGURES_DIR,
        NOTEBOOKS_DIR,
    )

    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
