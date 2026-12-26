"""Unit and integration tests for Phase 4 feature engineering."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from src.config import FEATURE_COLUMNS, RAW_DATA_DIR
from src.data_loader import DatasetNotFoundError, resolve_dataset_path
from src.feature_engineering import (
    TelcoFeatureEngineer,
    build_feature_preprocessor,
)
from src.preprocessing import clean_data, create_stratified_splits, separate_features_and_target
from tests.test_preprocessing import _sample_telco_rows


def _raw_csv_available() -> bool:
    try:
        resolve_dataset_path(raw_dir=RAW_DATA_DIR)
        return True
    except DatasetNotFoundError:
        return False


def test_feature_engineer_creates_expected_values_and_preserves_input() -> None:
    """Verify TenureGroup, ServiceCount, HasMultipleServices, and contract flags."""
    df = pd.DataFrame(
        [
            {
                "gender": "Female",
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
                "Contract": " Month-to-month ",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Mailed check",
                "MonthlyCharges": 20.0,
                "TotalCharges": 0.0,
            },
            {
                "gender": "Male",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "Yes",
                "tenure": 24,
                "PhoneService": "Yes",
                "MultipleLines": "Yes",
                "InternetService": "DSL",
                "OnlineSecurity": "Yes",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "One year",
                "PaperlessBilling": "No",
                "PaymentMethod": "Credit card (automatic)",
                "MonthlyCharges": 60.0,
                "TotalCharges": 1440.0,
            },
            {
                "gender": "Female",
                "SeniorCitizen": 1,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 80,
                "PhoneService": "No",
                "MultipleLines": "No phone service",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "Yes",
                "OnlineBackup": "Yes",
                "DeviceProtection": "Yes",
                "TechSupport": "Yes",
                "StreamingTV": "Yes",
                "StreamingMovies": "No",
                "Contract": "Two year",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Bank transfer (automatic)",
                "MonthlyCharges": 95.0,
                "TotalCharges": 7600.0,
            },
        ],
        columns=list(FEATURE_COLUMNS),
    )
    snapshot = df.copy()

    engineer = TelcoFeatureEngineer(multiple_services_threshold=3, drop_raw_contract=True)
    out = engineer.fit_transform(df)

    pd.testing.assert_frame_equal(df, snapshot)
    assert "Contract" not in out.columns
    assert list(out["TenureGroup"]) == ["0-12m", "13-24m", "49+m"]
    assert list(out["ServiceCount"]) == [1, 3, 5]
    assert list(out["HasMultipleServices"]) == [0, 1, 1]
    assert list(out["IsMonthToMonth"]) == [1, 0, 0]
    assert list(out["HasLongTermContract"]) == [0, 0, 1]


def test_feature_engineer_charge_growth_and_nan_tenure_safety() -> None:
    """Verify ChargeGrowth handles tenure==0 and NaN tenure without errors."""
    raw = _sample_telco_rows(4)
    X, _ = separate_features_and_target(clean_data(raw))
    X = X.iloc[:3].copy()
    X.iloc[0, X.columns.get_loc("tenure")] = 0
    X.iloc[0, X.columns.get_loc("MonthlyCharges")] = 50.0
    X.iloc[0, X.columns.get_loc("TotalCharges")] = 0.0

    X.iloc[1, X.columns.get_loc("tenure")] = 10
    X.iloc[1, X.columns.get_loc("MonthlyCharges")] = 90.0
    X.iloc[1, X.columns.get_loc("TotalCharges")] = 800.0

    X.iloc[2, X.columns.get_loc("tenure")] = np.nan

    engineer = TelcoFeatureEngineer(include_charge_growth=True)
    out = engineer.fit_transform(X)

    assert out.iloc[0]["ChargeGrowth"] == pytest.approx(0.0)
    assert out.iloc[1]["ChargeGrowth"] == pytest.approx(10.0)
    assert pd.isna(out.iloc[2]["TenureGroup"])
    assert pd.isna(out.iloc[2]["ChargeGrowth"])


def test_feature_engineer_clone_and_validation() -> None:
    """Verify Scikit-learn clone compatibility and clear input validation errors."""
    original = TelcoFeatureEngineer(
        multiple_services_threshold=4,
        drop_raw_contract=False,
        drop_total_charges=True,
        include_charge_growth=True,
    )
    cloned = clone(original)
    assert cloned.get_params() == original.get_params()

    with pytest.raises(TypeError, match="pandas DataFrame"):
        original.fit([[1, 2, 3]])  # type: ignore[arg-type]

    raw = _sample_telco_rows(2)
    X, _ = separate_features_and_target(clean_data(raw))
    with pytest.raises(ValueError, match="Missing required columns"):
        original.transform(X.drop(columns=["Contract"]))


def test_feature_pipeline_training_inference_parity_and_joblib(tmp_path: Path) -> None:
    """Confirm pipeline works identically in training, single-row inference, and joblib reload."""
    df = clean_data(_sample_telco_rows(15))
    X, y = separate_features_and_target(df)
    splits = create_stratified_splits(X, y)

    pipeline = build_feature_preprocessor()
    X_train_tx = pipeline.fit_transform(splits.X_train)
    single_row = splits.X_test.iloc[[0]].copy()
    single_tx = pipeline.transform(single_row)

    model_path = tmp_path / "feature_pipeline.joblib"
    joblib.dump(pipeline, model_path)
    reloaded = joblib.load(model_path)
    reloaded_single_tx = reloaded.transform(single_row)

    feature_names = list(pipeline.named_steps["preprocessor"].get_feature_names_out())
    assert len(feature_names) == X_train_tx.shape[1] == single_tx.shape[1]
    assert not np.isnan(X_train_tx).any()
    assert not np.isnan(single_tx).any()
    np.testing.assert_allclose(single_tx, reloaded_single_tx)

    for expected_name in ("ServiceCount", "HasMultipleServices", "IsMonthToMonth", "HasLongTermContract"):
        assert expected_name in feature_names
    assert any(name.startswith("TenureGroup_") for name in feature_names)


def test_feature_pipeline_no_test_leakage() -> None:
    """Confirm scaling statistics depend exclusively on X_train."""
    df = clean_data(_sample_telco_rows(15))
    X, y = separate_features_and_target(df)
    splits = create_stratified_splits(X, y)

    X_test_corrupted = splits.X_test.copy()
    X_test_corrupted.iloc[0, X_test_corrupted.columns.get_loc("MonthlyCharges")] = 100000.0
    X_test_corrupted.iloc[0, X_test_corrupted.columns.get_loc("tenure")] = np.nan

    pipeline = build_feature_preprocessor()
    pipeline.fit(splits.X_train)
    X_test_tx = pipeline.transform(X_test_corrupted)

    scaler = pipeline.named_steps["preprocessor"].named_transformers_["num_continuous"].named_steps["scaler"]
    assert scaler.mean_[1] == pytest.approx(splits.X_train["MonthlyCharges"].mean())
    assert not np.isnan(X_test_tx).any()


@pytest.mark.skipif(not _raw_csv_available(), reason="Raw IBM Telco CSV not present in data/raw/")
def test_real_dataset_feature_pipeline_integration() -> None:
    """Verify full feature engineering + preprocessing pipeline on authentic Telco splits."""
    from src.data_loader import load_raw_dataset

    cleaned = clean_data(load_raw_dataset())
    X, y = separate_features_and_target(cleaned)
    splits = create_stratified_splits(X, y)

    pipeline = build_feature_preprocessor()
    X_train_tx = pipeline.fit_transform(splits.X_train)
    X_val_tx = pipeline.transform(splits.X_val)
    X_test_tx = pipeline.transform(splits.X_test)

    assert X_train_tx.shape == (4507, 45)
    assert X_val_tx.shape == (1127, 45)
    assert X_test_tx.shape == (1409, 45)
    assert not np.isnan(X_train_tx).any()
    assert not np.isnan(X_val_tx).any()
    assert not np.isnan(X_test_tx).any()
