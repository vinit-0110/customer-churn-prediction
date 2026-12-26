"""Unit tests for dataset resolution, loading, and schema validation.

Note: Tests construct minimal temporary CSV fixtures inside pytest's `tmp_path`
strictly to verify schema validation and error handling logic. No synthetic
training datasets are written to project data directories.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.config import EXPECTED_COLUMNS, KAGGLE_DATASET_URL, PRIMARY_DATASET_FILENAME
from src.data_loader import (
    DatasetNotFoundError,
    DatasetValidationError,
    load_and_validate_dataset,
    main,
    resolve_dataset_path,
    validate_dataset_schema,
)


def _build_schema_fixture_df() -> pd.DataFrame:
    """Create a tiny valid 4-row Telco-schema DataFrame solely for unit testing."""
    rows = [
        {
            "customerID": "0001-TESTA",
            "gender": "Female",
            "SeniorCitizen": 0,
            "Partner": "Yes",
            "Dependents": "No",
            "tenure": 12,
            "PhoneService": "Yes",
            "MultipleLines": "No",
            "InternetService": "DSL",
            "OnlineSecurity": "Yes",
            "OnlineBackup": "No",
            "DeviceProtection": "No",
            "TechSupport": "No",
            "StreamingTV": "No",
            "StreamingMovies": "No",
            "Contract": "Month-to-month",
            "PaperlessBilling": "Yes",
            "PaymentMethod": "Electronic check",
            "MonthlyCharges": 55.25,
            "TotalCharges": "663.00",
            "Churn": "Yes",
        },
        {
            "customerID": "0002-TESTB",
            "gender": "Male",
            "SeniorCitizen": 1,
            "Partner": "No",
            "Dependents": "No",
            "tenure": 36,
            "PhoneService": "Yes",
            "MultipleLines": "Yes",
            "InternetService": "Fiber optic",
            "OnlineSecurity": "No",
            "OnlineBackup": "Yes",
            "DeviceProtection": "Yes",
            "TechSupport": "Yes",
            "StreamingTV": "Yes",
            "StreamingMovies": "No",
            "Contract": "One year",
            "PaperlessBilling": "No",
            "PaymentMethod": "Credit card (automatic)",
            "MonthlyCharges": 95.10,
            "TotalCharges": "3423.60",
            "Churn": "No",
        },
        {
            "customerID": "0003-TESTC",
            "gender": "Female",
            "SeniorCitizen": 0,
            "Partner": "Yes",
            "Dependents": "Yes",
            "tenure": 60,
            "PhoneService": "No",
            "MultipleLines": "No phone service",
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
            "MonthlyCharges": 45.00,
            "TotalCharges": "2700.00",
            "Churn": "No",
        },
        {
            "customerID": "0004-TESTD",
            "gender": "Male",
            "SeniorCitizen": 0,
            "Partner": "No",
            "Dependents": "No",
            "tenure": 0,
            "PhoneService": "Yes",
            "MultipleLines": "No",
            "InternetService": "No",
            "OnlineSecurity": "No internet service",
            "OnlineBackup": "No internet service",
            "DeviceProtection": "No internet service",
            "TechSupport": "No internet service",
            "StreamingTV": "No internet service",
            "StreamingMovies": "No internet service",
            "Contract": "Month-to-month",
            "PaperlessBilling": "Yes",
            "PaymentMethod": "Mailed check",
            "MonthlyCharges": 20.00,
            "TotalCharges": " ",
            "Churn": "No",
        },
    ]
    return pd.DataFrame(rows, columns=list(EXPECTED_COLUMNS))


def test_resolve_dataset_path_missing_raises_instructions(tmp_path: Path) -> None:
    """Missing dataset must raise DatasetNotFoundError with Kaggle instructions."""
    with pytest.raises(DatasetNotFoundError) as exc_info:
        resolve_dataset_path(raw_dir=tmp_path)

    message = str(exc_info.value)
    assert KAGGLE_DATASET_URL in message
    assert PRIMARY_DATASET_FILENAME in message


def test_resolve_dataset_path_finds_primary_or_fallback(tmp_path: Path) -> None:
    """Resolver finds WA_Fn-UseC_-Telco-Customer-Churn.csv and fallback dataset.csv."""
    fallback = tmp_path / "dataset.csv"
    fallback.write_text("dummy\n", encoding="utf-8")
    assert resolve_dataset_path(raw_dir=tmp_path) == fallback

    primary = tmp_path / PRIMARY_DATASET_FILENAME
    primary.write_text("dummy\n", encoding="utf-8")
    assert resolve_dataset_path(raw_dir=tmp_path) == primary


def test_load_and_validate_valid_csv(tmp_path: Path) -> None:
    """Valid schema CSV loads cleanly and captures blank TotalCharges warning."""
    csv_path = tmp_path / PRIMARY_DATASET_FILENAME
    df_fixture = _build_schema_fixture_df()
    df_fixture.to_csv(csv_path, index=False)

    loaded_df, report = load_and_validate_dataset(csv_path)

    assert report.is_valid is True
    assert report.num_rows == 4
    assert report.num_columns == 21
    assert report.missing_columns == []
    assert report.extra_columns == []
    assert report.blank_string_counts.get("TotalCharges") == 1
    assert report.total_charges_unparseable_count == 1
    assert report.target_distribution == {"No": 3, "Yes": 1}
    assert report.churn_rate == pytest.approx(0.25)
    assert loaded_df.shape == (4, 21)


def test_validate_missing_columns_fails(tmp_path: Path) -> None:
    """Dropping required columns must fail validation and raise DatasetValidationError."""
    csv_path = tmp_path / "invalid_cols.csv"
    df_bad = _build_schema_fixture_df().drop(columns=["Contract", "MonthlyCharges"])
    df_bad.to_csv(csv_path, index=False)

    with pytest.raises(DatasetValidationError) as exc_info:
        load_and_validate_dataset(csv_path)

    assert "Contract" in str(exc_info.value)
    assert "MonthlyCharges" in str(exc_info.value)


def test_validate_invalid_target_values_fails() -> None:
    """Unexpected target labels outside {'Yes', 'No'} must fail validation."""
    df_bad = _build_schema_fixture_df()
    df_bad.loc[0, "Churn"] = "Maybe"

    report = validate_dataset_schema(df_bad, min_expected_rows=1)

    assert report.is_valid is False
    assert any("Maybe" in err for err in report.errors)


def test_validate_detects_duplicates_and_anomalies() -> None:
    """Validator flags duplicate customer IDs, unexpected categories, and negative numbers."""
    df_bad = _build_schema_fixture_df()
    df_bad.loc[1, "customerID"] = df_bad.loc[0, "customerID"]
    df_bad.loc[0, "tenure"] = -3
    df_bad.loc[0, "SeniorCitizen"] = 2
    df_bad.loc[0, "Contract"] = "Weekly"

    report = validate_dataset_schema(df_bad, min_expected_rows=1)

    assert report.duplicate_customer_ids == 1
    assert "tenure" in report.numeric_anomalies
    assert "SeniorCitizen" in report.numeric_anomalies
    assert report.unexpected_categorical_values == {"Contract": ["Weekly"]}


def test_validate_empty_dataframe_fails() -> None:
    """Empty CSV with headers only must fail validation."""
    df_empty = _build_schema_fixture_df().iloc[0:0]
    report = validate_dataset_schema(df_empty, min_expected_rows=1)
    assert report.is_valid is False
    assert any("0 rows" in err for err in report.errors)


def test_cli_returns_nonzero_when_missing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """CLI exits with code 1 and prints instructions when dataset file is absent."""
    missing = tmp_path / "missing.csv"
    exit_code = main(["--data-path", str(missing)])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert KAGGLE_DATASET_URL in captured.err
