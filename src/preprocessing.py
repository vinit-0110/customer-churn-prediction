"""Data cleaning, target separation, stratified splitting, and Scikit-learn preprocessing."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    BINARY_NUMERIC_COLUMNS,
    CATEGORICAL_COLUMNS,
    CONTINUOUS_NUMERIC_COLUMNS,
    FEATURE_COLUMNS,
    ID_COLUMN,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    TARGET_COLUMN,
    TARGET_MAPPING,
    TEST_SIZE,
    VALIDATION_SIZE,
)
from src.data_loader import load_and_validate_dataset

CLEANED_DATASET_FILENAME = "cleaned_telco_churn.csv"


@dataclass
class DatasetSplits:
    """Container holding stratified train, validation, and test feature/target splits."""

    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series


def clean_data(df: pd.DataFrame, drop_duplicates: bool = True) -> pd.DataFrame:
    """Clean raw Telco data deterministically without cross-row statistics.

    Performs strictly row-local cleaning so zero train/test leakage occurs:
    - Strips whitespace from string columns and converts empty strings to NaN.
    - Converts TotalCharges, MonthlyCharges, tenure, and SeniorCitizen to numeric.
    - Sets TotalCharges = 0.0 for new customers (tenure == 0) whose TotalCharges is blank.
    - Optionally removes exact duplicate rows.
    """
    cleaned = df.copy()

    # Strip whitespace across object/string columns and normalize blank strings to NaN.
    for col in cleaned.columns:
        if pd.api.types.is_object_dtype(cleaned[col]) or pd.api.types.is_string_dtype(cleaned[col]):
            stripped = cleaned[col].where(cleaned[col].isna(), cleaned[col].astype(str).str.strip())
            cleaned[col] = stripped.replace("", np.nan)

    for col in ("SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"):
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    # Domain rule: customers at tenure == 0 have not yet completed a billing cycle.
    if "TotalCharges" in cleaned.columns and "tenure" in cleaned.columns:
        zero_tenure_missing = cleaned["TotalCharges"].isna() & (cleaned["tenure"] == 0)
        cleaned.loc[zero_tenure_missing, "TotalCharges"] = 0.0

    if "SeniorCitizen" in cleaned.columns and cleaned["SeniorCitizen"].notna().all():
        cleaned["SeniorCitizen"] = cleaned["SeniorCitizen"].astype(int)

    if drop_duplicates:
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    else:
        cleaned = cleaned.reset_index(drop=True)

    return cleaned


def encode_target(series: pd.Series) -> pd.Series:
    """Encode Churn labels ('No'/'Yes' or 0/1) to binary integers (0/1)."""
    if pd.api.types.is_numeric_dtype(series):
        invalid = set(series.dropna().unique()) - {0, 1}
        if invalid:
            raise ValueError(f"Numeric target contains invalid values: {sorted(invalid)}")
        return series.astype(int)

    normalized = series.astype(str).str.strip()
    unmapped = sorted(set(normalized.unique()) - set(TARGET_MAPPING.keys()))
    if unmapped:
        raise ValueError(
            f"Target column contains unrecognized values {unmapped}. "
            f"Expected {sorted(TARGET_MAPPING.keys())}."
        )
    return normalized.map(TARGET_MAPPING).astype(int)


def separate_features_and_target(
    df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
    id_col: str = ID_COLUMN,
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate predictive features from identifier and binary target columns."""
    if target_col not in df.columns:
        raise KeyError(f"Target column '{target_col}' not found in DataFrame.")

    y = encode_target(df[target_col])
    drop_cols = [col for col in (id_col, target_col) if col in df.columns]
    X = df.drop(columns=drop_cols).copy()
    return X, y


def prepare_inference_features(
    df: pd.DataFrame,
    expected_features: Sequence[str] = FEATURE_COLUMNS,
) -> pd.DataFrame:
    """Clean and align input features for prediction without dropping rows."""
    cleaned = clean_data(df, drop_duplicates=False)
    drop_cols = [col for col in (ID_COLUMN, TARGET_COLUMN) if col in cleaned.columns]
    features = cleaned.drop(columns=drop_cols)

    missing = [col for col in expected_features if col not in features.columns]
    if missing:
        raise ValueError(f"Missing required feature columns for inference: {missing}")

    return features.loc[:, list(expected_features)].copy()


def build_preprocessor(
    continuous_cols: Sequence[str] = CONTINUOUS_NUMERIC_COLUMNS,
    binary_cols: Sequence[str] = BINARY_NUMERIC_COLUMNS,
    categorical_cols: Sequence[str] = CATEGORICAL_COLUMNS,
    scale_numeric: bool = True,
) -> ColumnTransformer:
    """Build a Scikit-learn ColumnTransformer for numerical and categorical features."""
    continuous_steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if scale_numeric:
        continuous_steps.append(("scaler", StandardScaler()))

    continuous_pipeline = Pipeline(steps=continuous_steps)

    binary_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    drop="if_binary",
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    transformers: list[tuple[str, object, list[str]]] = []
    if continuous_cols:
        transformers.append(("num_continuous", continuous_pipeline, list(continuous_cols)))
    if binary_cols:
        transformers.append(("num_binary", binary_pipeline, list(binary_cols)))
    if categorical_cols:
        transformers.append(("cat", categorical_pipeline, list(categorical_cols)))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )


def create_stratified_splits(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    val_size: float = VALIDATION_SIZE,
    random_state: int = RANDOM_STATE,
) -> DatasetSplits:
    """Create stratified train, validation, and test splits preserving churn rate."""
    if not (0.0 < test_size < 1.0):
        raise ValueError(f"test_size must be in (0, 1); got {test_size}.")
    if not (0.0 < val_size < 1.0):
        raise ValueError(f"val_size must be in (0, 1); got {val_size}.")

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=val_size,
        stratify=y_train_val,
        random_state=random_state,
    )

    return DatasetSplits(
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
    )


def run_preprocessing_pipeline(
    data_path: Path | str | None = None,
    output_dir: Path = PROCESSED_DATA_DIR,
    save_cleaned: bool = True,
) -> tuple[pd.DataFrame, DatasetSplits, ColumnTransformer]:
    """Load raw data, clean it, create stratified splits, and fit preprocessor on train only."""
    raw_df, _ = load_and_validate_dataset(data_path=data_path)
    cleaned_df = clean_data(raw_df)

    if save_cleaned:
        output_dir.mkdir(parents=True, exist_ok=True)
        cleaned_path = output_dir / CLEANED_DATASET_FILENAME
        cleaned_df.to_csv(cleaned_path, index=False)

    X, y = separate_features_and_target(cleaned_df)
    splits = create_stratified_splits(X, y)

    preprocessor = build_preprocessor()
    preprocessor.fit(splits.X_train)

    return cleaned_df, splits, preprocessor


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point to clean the raw dataset and verify preprocessing splits."""
    parser = argparse.ArgumentParser(
        description="Run Phase 2 data cleaning and preprocessing pipeline verification."
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default=None,
        help="Optional path to the raw CSV dataset.",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Skip writing cleaned CSV to data/processed/.",
    )
    args = parser.parse_args(argv)

    cleaned_df, splits, preprocessor = run_preprocessing_pipeline(
        data_path=args.data_path,
        save_cleaned=not args.no_save,
    )

    X_train_tx = preprocessor.transform(splits.X_train)
    X_val_tx = preprocessor.transform(splits.X_val)
    X_test_tx = preprocessor.transform(splits.X_test)
    feature_names = preprocessor.get_feature_names_out()

    print(f"Cleaned Dataset    : {cleaned_df.shape[0]} rows x {cleaned_df.shape[1]} columns")
    print(f"Remaining NaNs     : {int(cleaned_df.isna().sum().sum())}")
    print(
        f"Split Sizes        : train={len(splits.X_train)}, "
        f"val={len(splits.X_val)}, test={len(splits.X_test)}"
    )
    print(
        f"Churn Rates        : train={splits.y_train.mean():.4f}, "
        f"val={splits.y_val.mean():.4f}, test={splits.y_test.mean():.4f}"
    )
    print(
        f"Transformed Shapes : train={X_train_tx.shape}, "
        f"val={X_val_tx.shape}, test={X_test_tx.shape}"
    )
    print(f"Encoded Features   : {len(feature_names)} columns")
    if not args.no_save:
        print(f"Saved Cleaned CSV  : {PROCESSED_DATA_DIR / CLEANED_DATASET_FILENAME}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
