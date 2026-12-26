"""Unit and integration tests for Phase 2 data cleaning and preprocessing."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import EXPECTED_COLUMNS, FEATURE_COLUMNS, ID_COLUMN, RAW_DATA_DIR, TARGET_COLUMN
from src.data_loader import DatasetNotFoundError, resolve_dataset_path
from src.preprocessing import (
    build_preprocessor,
    clean_data,
    create_stratified_splits,
    encode_target,
    prepare_inference_features,
    run_preprocessing_pipeline,
    separate_features_and_target,
)


def _sample_telco_rows(n_per_class: int = 12) -> pd.DataFrame:
    """Create a minimal synthetic Telco-schema DataFrame for isolated unit tests."""
    rows = []
    for idx in range(n_per_class * 2):
        is_churn = idx >= n_per_class
        rows.append(
            {
                "customerID": f"TEST-{idx:04d}",
                "gender": "Female" if idx % 2 == 0 else "Male",
                "SeniorCitizen": 1 if idx % 5 == 0 else 0,
                "Partner": "Yes" if idx % 3 == 0 else "No",
                "Dependents": "No" if idx % 2 == 0 else "Yes",
                "tenure": 0 if idx == 0 else (idx % 48) + 1,
                "PhoneService": "Yes",
                "MultipleLines": "No" if idx % 2 == 0 else "Yes",
                "InternetService": "Fiber optic" if is_churn else "DSL",
                "OnlineSecurity": "No" if is_churn else "Yes",
                "OnlineBackup": "No",
                "DeviceProtection": "Yes" if idx % 4 == 0 else "No",
                "TechSupport": "No" if is_churn else "Yes",
                "StreamingTV": "Yes" if idx % 2 == 0 else "No",
                "StreamingMovies": "No",
                "Contract": "Month-to-month" if is_churn else ("One year" if idx % 2 == 0 else "Two year"),
                "PaperlessBilling": "Yes" if idx % 2 == 0 else "No",
                "PaymentMethod": "Electronic check" if is_churn else "Credit card (automatic)",
                "MonthlyCharges": 70.0 + (idx % 10) * 3.5,
                "TotalCharges": " " if idx == 0 else f"{(idx + 1) * 75.5:.2f}",
                "Churn": "Yes" if is_churn else "No",
            }
        )
    return pd.DataFrame(rows, columns=list(EXPECTED_COLUMNS))


def _raw_csv_available() -> bool:
    try:
        resolve_dataset_path(raw_dir=RAW_DATA_DIR)
        return True
    except DatasetNotFoundError:
        return False


def test_clean_data_handles_total_charges_whitespace_and_duplicates() -> None:
    """Verify TotalCharges coercion, tenure==0 fill, string stripping, and dedup."""
    df = _sample_telco_rows(4)
    # Row 0 has tenure=0, TotalCharges=" " -> should become 0.0
    # Row 1 has tenure>0; set blank TotalCharges -> should become NaN for pipeline imputation
    df.loc[1, "TotalCharges"] = "   "
    df.loc[2, "Contract"] = "  One year  "
    df_with_dup = pd.concat([df, df.iloc[[2]]], ignore_index=True)

    original_snapshot = df_with_dup.copy()
    cleaned = clean_data(df_with_dup, drop_duplicates=True)

    # Caller's DataFrame must not be mutated
    pd.testing.assert_frame_equal(df_with_dup, original_snapshot)

    assert len(cleaned) == len(df)
    assert pd.api.types.is_float_dtype(cleaned["TotalCharges"])
    assert cleaned.loc[0, "TotalCharges"] == pytest.approx(0.0)
    assert np.isnan(cleaned.loc[1, "TotalCharges"])
    assert cleaned.loc[2, "Contract"] == "One year"


def test_separate_features_and_target_drops_id_and_maps_target() -> None:
    """Verify customerID and Churn are removed from X and Churn maps to 0/1."""
    df = clean_data(_sample_telco_rows(5))
    X, y = separate_features_and_target(df)

    assert ID_COLUMN not in X.columns
    assert TARGET_COLUMN not in X.columns
    assert list(X.columns) == list(FEATURE_COLUMNS)
    assert set(y.unique()) == {0, 1}
    assert y.sum() == 5

    with pytest.raises(KeyError):
        separate_features_and_target(df.drop(columns=[TARGET_COLUMN]))

    bad_target = df.copy()
    bad_target.loc[0, TARGET_COLUMN] = "Unknown"
    with pytest.raises(ValueError):
        encode_target(bad_target[TARGET_COLUMN])


def test_prepare_inference_features_preserves_rows_and_validates_columns() -> None:
    """Verify inference feature alignment keeps duplicates and checks required columns."""
    df = _sample_telco_rows(3)
    df_dup = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    features = prepare_inference_features(df_dup)

    assert len(features) == len(df_dup)
    assert list(features.columns) == list(FEATURE_COLUMNS)
    assert features.iloc[0]["TotalCharges"] == pytest.approx(0.0)

    with pytest.raises(ValueError, match="Missing required feature columns"):
        prepare_inference_features(df.drop(columns=["Contract"]))


def test_create_stratified_splits_disjoint_and_balanced() -> None:
    """Verify train/val/test splits are disjoint, reproducible, and stratified."""
    df = clean_data(_sample_telco_rows(25))
    X, y = separate_features_and_target(df)

    splits_a = create_stratified_splits(X, y, test_size=0.2, val_size=0.2, random_state=42)
    splits_b = create_stratified_splits(X, y, test_size=0.2, val_size=0.2, random_state=42)

    train_idx = set(splits_a.X_train.index)
    val_idx = set(splits_a.X_val.index)
    test_idx = set(splits_a.X_test.index)

    assert train_idx.isdisjoint(val_idx)
    assert train_idx.isdisjoint(test_idx)
    assert val_idx.isdisjoint(test_idx)
    assert len(train_idx) + len(val_idx) + len(test_idx) == len(df)

    # Balanced 50/50 sample should remain ~50/50 in all splits
    assert splits_a.y_train.mean() == pytest.approx(0.5, abs=0.05)
    assert splits_a.y_val.mean() == pytest.approx(0.5, abs=0.1)
    assert splits_a.y_test.mean() == pytest.approx(0.5, abs=0.05)

    pd.testing.assert_frame_equal(splits_a.X_train, splits_b.X_train)
    pd.testing.assert_frame_equal(splits_a.X_test, splits_b.X_test)


def test_preprocessor_fits_without_test_leakage_and_handles_unknown_categories() -> None:
    """Confirm scaler/imputer learn strictly from train and handle unseen categories."""
    df = clean_data(_sample_telco_rows(15))
    X, y = separate_features_and_target(df)
    splits = create_stratified_splits(X, y, test_size=0.2, val_size=0.2, random_state=42)

    # Inject extreme values into test set only; fitted train statistics must remain unaffected.
    X_test_mod = splits.X_test.copy()
    X_test_mod.iloc[0, X_test_mod.columns.get_loc("MonthlyCharges")] = 99999.0
    X_test_mod.iloc[0, X_test_mod.columns.get_loc("TotalCharges")] = np.nan
    X_test_mod.iloc[0, X_test_mod.columns.get_loc("Contract")] = "Quarterly"

    preprocessor = build_preprocessor()
    X_train_tx = preprocessor.fit_transform(splits.X_train)
    with pytest.warns(UserWarning, match="Found unknown categories"):
        X_test_tx = preprocessor.transform(X_test_mod)

    feature_names = list(preprocessor.get_feature_names_out())
    assert len(feature_names) == X_train_tx.shape[1] == X_test_tx.shape[1]
    assert not np.isnan(X_train_tx).any()
    assert not np.isnan(X_test_tx).any()

    # Verify scaler mean matches X_train mean, NOT contaminated by 99999.0 in X_test
    fitted_scaler = preprocessor.named_transformers_["num_continuous"].named_steps["scaler"]
    expected_train_mc_mean = splits.X_train["MonthlyCharges"].mean()
    assert fitted_scaler.mean_[1] == pytest.approx(expected_train_mc_mean)

    # Verify binary SeniorCitizen column was kept in {0, 1} rather than z-scored
    sc_idx = feature_names.index("SeniorCitizen")
    assert set(np.unique(X_train_tx[:, sc_idx])).issubset({0.0, 1.0})


@pytest.mark.skipif(not _raw_csv_available(), reason="Raw IBM Telco CSV not present in data/raw/")
def test_real_dataset_preprocessing_end_to_end() -> None:
    """Validate preprocessing pipeline on the authentic 7,043-row IBM Telco dataset."""
    cleaned_df, splits, preprocessor = run_preprocessing_pipeline(save_cleaned=False)

    assert cleaned_df.shape == (7043, 21)
    assert cleaned_df.isna().sum().sum() == 0
    assert pd.api.types.is_float_dtype(cleaned_df["TotalCharges"])
    assert (cleaned_df.loc[cleaned_df["tenure"] == 0, "TotalCharges"] == 0.0).all()

    X_train_tx = preprocessor.transform(splits.X_train)
    X_val_tx = preprocessor.transform(splits.X_val)
    X_test_tx = preprocessor.transform(splits.X_test)

    assert not np.isnan(X_train_tx).any()
    assert not np.isnan(X_val_tx).any()
    assert not np.isnan(X_test_tx).any()
    assert len(splits.X_train) + len(splits.X_val) + len(splits.X_test) == 7043
    assert splits.y_test.mean() == pytest.approx(0.2654, abs=0.005)
