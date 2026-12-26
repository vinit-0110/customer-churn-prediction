
"""Tests for individual and batch customer churn prediction."""

import numpy as np
import pandas as pd
import pytest

from app.components.metrics import compute_upload_signature, reconcile_batch_session_state
from src.predict import (
    classify_risk,
    generate_retention_recommendations,
    predict_customers,
    predict_csv,
    predict_single_customer,
    validate_customer_consistency,
    validate_inference_dataframe,
)


class MockChurnModel:
    """Simple model that returns predetermined churn probabilities."""

    def predict_proba(self, X):
        probabilities = np.array([0.10, 0.50, 0.85])[:len(X)]
        return np.column_stack((1 - probabilities, probabilities))


@pytest.fixture
def mock_model():
    return MockChurnModel()


@pytest.fixture
def mock_metadata():
    return {
        "raw_feature_columns": ["tenure"],
        "classification_threshold": 0.50,
    }


@pytest.fixture
def customer_data():
    return pd.DataFrame(
        {
            "tenure": [5, 24, 60],
            "customerID": ["C001", "C002", "C003"],
        }
    )


def test_classify_risk_low():
    assert classify_risk(0.20) == "Low"


def test_classify_risk_medium():
    assert classify_risk(0.50) == "Medium"


def test_classify_risk_high():
    assert classify_risk(0.80) == "High"


def test_predict_customers_returns_expected_columns(
    mock_model,
    mock_metadata,
    customer_data,
):
    result = predict_customers(
        customer_data,
        model=mock_model,
        metadata=mock_metadata,
    )

    expected_columns = {
        "customerID",
        "churn_probability",
        "churn_probability_percent",
        "predicted_churn",
        "predicted_label",
        "risk_level",
        "decision_threshold",
    }

    assert expected_columns.issubset(result.columns)
    assert len(result) == 3


def test_predict_customers_returns_correct_probabilities(
    mock_model,
    mock_metadata,
    customer_data,
):
    result = predict_customers(
        customer_data,
        model=mock_model,
        metadata=mock_metadata,
    )

    assert result["churn_probability"].tolist() == pytest.approx(
        [0.10, 0.50, 0.85]
    )


def test_predict_customers_returns_correct_labels(
    mock_model,
    mock_metadata,
    customer_data,
):
    result = predict_customers(
        customer_data,
        model=mock_model,
        metadata=mock_metadata,
    )

    assert result["predicted_label"].tolist() == [
        "No",
        "Yes",
        "Yes",
    ]


def test_predict_customers_returns_correct_risk_levels(
    mock_model,
    mock_metadata,
    customer_data,
):
    result = predict_customers(
        customer_data,
        model=mock_model,
        metadata=mock_metadata,
    )

    assert result["risk_level"].tolist() == [
        "Low",
        "Medium",
        "High",
    ]


def test_predict_customers_without_customer_id(
    mock_model,
    mock_metadata,
):
    customers = pd.DataFrame({"tenure": [12]})

    result = predict_customers(
        customers,
        model=mock_model,
        metadata=mock_metadata,
    )

    assert "customerID" not in result.columns
    assert len(result) == 1


def test_predict_customers_empty_dataframe_raises_error(
    mock_model,
    mock_metadata,
):
    with pytest.raises(ValueError, match="empty"):
        predict_customers(
            pd.DataFrame(),
            model=mock_model,
            metadata=mock_metadata,
        )


def test_predict_customers_missing_feature_raises_error(
    mock_model,
    mock_metadata,
):
    customers = pd.DataFrame({"MonthlyCharges": [50.0]})

    with pytest.raises(ValueError, match="Missing required feature"):
        predict_customers(
            customers,
            model=mock_model,
            metadata=mock_metadata,
        )


def test_predict_single_customer(
    mock_model,
    mock_metadata,
):
    customer = {"tenure": 12}

    result = predict_single_customer(
        customer,
        model=mock_model,
        metadata=mock_metadata,
    )

    assert result["churn_probability"] == pytest.approx(0.10)
    assert result["predicted_label"] == "No"
    assert result["risk_level"] == "Low"


def test_predict_csv_saves_results(
    tmp_path,
    mock_model,
    mock_metadata,
):
    input_path = tmp_path / "customers.csv"
    output_path = tmp_path / "predictions.csv"

    pd.DataFrame(
        {
            "tenure": [5, 24, 60],
            "customerID": ["C001", "C002", "C003"],
        }
    ).to_csv(input_path, index=False)

    result = predict_csv(
        input_path,
        output_path,
        model=mock_model,
        metadata=mock_metadata,
    )

    assert output_path.exists()
    assert len(result) == 3

    saved = pd.read_csv(output_path)

    assert len(saved) == 3
    assert "risk_level" in saved.columns


def test_predict_csv_missing_file_raises_error(
    tmp_path,
    mock_model,
    mock_metadata,
):
    input_path = tmp_path / "missing.csv"
    output_path = tmp_path / "predictions.csv"

    with pytest.raises(FileNotFoundError):
        predict_csv(
            input_path,
            output_path,
            model=mock_model,
            metadata=mock_metadata,
        )


def test_validate_inference_dataframe_rejects_bad_numeric_and_negative() -> None:
    """Reject malformed numeric strings, negative values, and invalid SeniorCitizen."""
    bad_str = pd.DataFrame({"tenure": ["abc"], "MonthlyCharges": [50.0]})
    with pytest.raises(ValueError, match="non-numeric"):
        validate_inference_dataframe(bad_str, ["tenure", "MonthlyCharges"])

    neg_val = pd.DataFrame({"tenure": [-2], "MonthlyCharges": [50.0]})
    with pytest.raises(ValueError, match="negative"):
        validate_inference_dataframe(neg_val, ["tenure", "MonthlyCharges"])

    bad_sc = pd.DataFrame({"SeniorCitizen": [2]})
    with pytest.raises(ValueError, match="SeniorCitizen"):
        validate_inference_dataframe(bad_sc, ["SeniorCitizen"])


def test_validate_customer_consistency_enforces_telco_rules() -> None:
    """Catch logical mismatches like PhoneService=No with MultipleLines=Yes."""
    base = {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 6,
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
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 85.0,
        "TotalCharges": 510.0,
    }
    assert validate_customer_consistency(base) == []

    bad_phone = {**base, "PhoneService": "No", "MultipleLines": "Yes"}
    assert any("Multiple Lines" in err for err in validate_customer_consistency(bad_phone))

    bad_net = {**base, "InternetService": "No", "OnlineSecurity": "Yes"}
    assert any("No internet service" in err for err in validate_customer_consistency(bad_net))

    bad_zero_tenure = {**base, "tenure": 0, "TotalCharges": 100.0}
    assert any("0 months of tenure" in err for err in validate_customer_consistency(bad_zero_tenure))

    recs = generate_retention_recommendations(base, "High")
    assert len(recs) >= 3


def test_batch_session_state_clears_stale_predictions_on_new_upload() -> None:
    """Verify uploading a different CSV or clearing upload wipes old batch predictions."""
    state: dict[str, object] = {}
    sig_a = compute_upload_signature("batch_a.csv", b"col1\n1\n")
    sig_b = compute_upload_signature("batch_b.csv", b"col1\n2\n")

    assert reconcile_batch_session_state(state, sig_a) is True
    state["batch_predictions"] = pd.DataFrame({"churn_probability": [0.9]})

    # Same file re-render preserves predictions
    assert reconcile_batch_session_state(state, sig_a) is False
    assert "batch_predictions" in state

    # New file upload immediately clears stale predictions
    assert reconcile_batch_session_state(state, sig_b) is True
    assert "batch_predictions" not in state
    assert state["batch_file_signature"] == sig_b

    # Clearing upload wipes both predictions and signature
    state["batch_predictions"] = pd.DataFrame({"churn_probability": [0.1]})
    assert reconcile_batch_session_state(state, None) is True
    assert "batch_predictions" not in state
    assert "batch_file_signature" not in state
