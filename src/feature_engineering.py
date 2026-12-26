"""Reproducible, leakage-free domain feature engineering for Telco Customer Churn."""

from __future__ import annotations

import argparse
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from src.config import BINARY_NUMERIC_COLUMNS, CATEGORICAL_COLUMNS, CONTINUOUS_NUMERIC_COLUMNS
from src.data_loader import load_raw_dataset
from src.preprocessing import clean_data, create_stratified_splits, separate_features_and_target, build_preprocessor

SERVICE_COLUMNS: tuple[str, ...] = (
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
)

TENURE_GROUP_BINS: tuple[float, ...] = (-1.0, 12.0, 24.0, 48.0, float("inf"))
TENURE_GROUP_LABELS: tuple[str, ...] = ("0-12m", "13-24m", "25-48m", "49+m")
DEFAULT_MULTIPLE_SERVICES_THRESHOLD: int = 3

REQUIRED_INPUT_COLUMNS: tuple[str, ...] = (
    "tenure",
    "Contract",
    "MonthlyCharges",
    "TotalCharges",
    *SERVICE_COLUMNS,
)


class TelcoFeatureEngineer(BaseEstimator, TransformerMixin):
    """Scikit-learn-compatible transformer generating domain-grounded churn features.

    All transformations are strictly row-local and deterministic, ensuring zero
    train/test leakage and identical behavior at training and prediction time.

    Engineered features:
    - TenureGroup: Categorical lifecycle cohort ('0-12m', '13-24m', '25-48m', '49+m')
      capturing the sharp non-linear churn drop-off after year 1.
    - ServiceCount: Count of active subscribed services (0-8) measuring ecosystem depth.
    - HasMultipleServices: Binary flag (ServiceCount >= threshold) identifying bundled accounts.
    - IsMonthToMonth: Binary flag for flexible month-to-month contracts (high attrition tier).
    - HasLongTermContract: Binary flag for multi-year ('Two year') commitment contracts.
      When drop_raw_contract=True, IsMonthToMonth and HasLongTermContract encode all three
      contract levels without duplicate one-hot columns ('One year' serves as baseline 0/0).
    - ChargeGrowth (optional): MonthlyCharges minus historical average monthly spend
      (TotalCharges / tenure for tenure > 0), avoiding the r=0.9963 redundancy of
      AverageMonthlyValue with MonthlyCharges.
    """

    def __init__(
        self,
        multiple_services_threshold: int = DEFAULT_MULTIPLE_SERVICES_THRESHOLD,
        drop_raw_contract: bool = True,
        drop_total_charges: bool = False,
        include_charge_growth: bool = False,
    ) -> None:
        self.multiple_services_threshold = multiple_services_threshold
        self.drop_raw_contract = drop_raw_contract
        self.drop_total_charges = drop_total_charges
        self.include_charge_growth = include_charge_growth

    def fit(self, X: pd.DataFrame, y: Any = None) -> TelcoFeatureEngineer:
        """Validate input schema; no cross-row statistics are learned."""
        self._validate_input(X)
        self.feature_names_in_ = np.asarray(list(X.columns), dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Create engineered features on a copy of the input DataFrame."""
        self._validate_input(X)
        df = X.copy()

        # Preserve NaN values as np.nan so downstream pipeline imputers handle missing tenure safely.
        tenure_numeric = pd.to_numeric(df["tenure"], errors="coerce")
        tenure_binned = pd.cut(
            tenure_numeric,
            bins=list(TENURE_GROUP_BINS),
            labels=list(TENURE_GROUP_LABELS),
        )
        df["TenureGroup"] = tenure_binned.astype("object")

        service_frame = df.loc[:, list(SERVICE_COLUMNS)].apply(
            lambda col: col.astype("string").str.strip().eq("Yes").fillna(False)
        )
        df["ServiceCount"] = service_frame.sum(axis=1).astype(int)
        df["HasMultipleServices"] = (
            df["ServiceCount"] >= self.multiple_services_threshold
        ).astype(int)

        contract_clean = df["Contract"].astype("string").str.strip()
        df["IsMonthToMonth"] = contract_clean.eq("Month-to-month").fillna(False).astype(int)
        df["HasLongTermContract"] = contract_clean.eq("Two year").fillna(False).astype(int)

        if self.include_charge_growth:
            monthly = pd.to_numeric(df["MonthlyCharges"], errors="coerce")
            total = pd.to_numeric(df["TotalCharges"], errors="coerce")
            avg_monthly = np.where(
                tenure_numeric.isna(),
                np.nan,
                np.where(tenure_numeric > 0, total / tenure_numeric, monthly),
            )
            df["ChargeGrowth"] = monthly - avg_monthly

        cols_to_drop: list[str] = []
        if self.drop_raw_contract and "Contract" in df.columns:
            cols_to_drop.append("Contract")
        if self.drop_total_charges and "TotalCharges" in df.columns:
            cols_to_drop.append("TotalCharges")
        if cols_to_drop:
            df = df.drop(columns=cols_to_drop)

        return df

    def get_feature_names_out(
        self, input_features: Sequence[str] | None = None
    ) -> np.ndarray:
        """Return output column names preserving Scikit-learn introspection."""
        if input_features is not None:
            cols = list(input_features)
        elif hasattr(self, "feature_names_in_"):
            cols = list(self.feature_names_in_)
        else:
            raise ValueError("input_features must be provided before fitting.")

        engineered = [
            "TenureGroup",
            "ServiceCount",
            "HasMultipleServices",
            "IsMonthToMonth",
            "HasLongTermContract",
        ]
        if self.include_charge_growth:
            engineered.append("ChargeGrowth")

        out_cols = [c for c in cols if c not in self._dropped_columns()] + [
            c for c in engineered if c not in cols
        ]
        return np.asarray(out_cols, dtype=object)

    def _dropped_columns(self) -> set[str]:
        dropped: set[str] = set()
        if self.drop_raw_contract:
            dropped.add("Contract")
        if self.drop_total_charges:
            dropped.add("TotalCharges")
        return dropped

    @staticmethod
    def _validate_input(X: pd.DataFrame) -> None:
        if not isinstance(X, pd.DataFrame):
            raise TypeError(f"TelcoFeatureEngineer expects a pandas DataFrame, got {type(X).__name__}.")
        missing = [col for col in REQUIRED_INPUT_COLUMNS if col not in X.columns]
        if missing:
            raise ValueError(f"Missing required columns for feature engineering: {missing}")


def get_engineered_column_groups(
    drop_raw_contract: bool = True,
    drop_total_charges: bool = False,
    include_charge_growth: bool = False,
) -> tuple[list[str], list[str], list[str]]:
    """Return (continuous_cols, binary_cols, categorical_cols) after feature engineering."""
    continuous_cols = [
        col
        for col in CONTINUOUS_NUMERIC_COLUMNS
        if not (drop_total_charges and col == "TotalCharges")
    ]
    continuous_cols.append("ServiceCount")
    if include_charge_growth:
        continuous_cols.append("ChargeGrowth")

    binary_cols = list(BINARY_NUMERIC_COLUMNS) + [
        "HasMultipleServices",
        "IsMonthToMonth",
        "HasLongTermContract",
    ]

    categorical_cols = [
        col
        for col in CATEGORICAL_COLUMNS
        if not (drop_raw_contract and col == "Contract")
    ]
    categorical_cols.append("TenureGroup")

    return continuous_cols, binary_cols, categorical_cols


def build_feature_preprocessor(
    multiple_services_threshold: int = DEFAULT_MULTIPLE_SERVICES_THRESHOLD,
    drop_raw_contract: bool = True,
    drop_total_charges: bool = False,
    include_charge_growth: bool = False,
    scale_numeric: bool = True,
) -> Pipeline:
    """Build a complete leak-free feature engineering + preprocessing Pipeline."""
    continuous_cols, binary_cols, categorical_cols = get_engineered_column_groups(
        drop_raw_contract=drop_raw_contract,
        drop_total_charges=drop_total_charges,
        include_charge_growth=include_charge_growth,
    )

    engineer = TelcoFeatureEngineer(
        multiple_services_threshold=multiple_services_threshold,
        drop_raw_contract=drop_raw_contract,
        drop_total_charges=drop_total_charges,
        include_charge_growth=include_charge_growth,
    )
    preprocessor: ColumnTransformer = build_preprocessor(
        continuous_cols=continuous_cols,
        binary_cols=binary_cols,
        categorical_cols=categorical_cols,
        scale_numeric=scale_numeric,
    )

    return Pipeline(
        steps=[
            ("feature_engineering", engineer),
            ("preprocessor", preprocessor),
        ]
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point to inspect engineered features on the stratified training split."""
    parser = argparse.ArgumentParser(
        description="Verify Phase 4 feature engineering pipeline on training data."
    )
    parser.add_argument(
        "--include-charge-growth",
        action="store_true",
        help="Include experimental ChargeGrowth feature.",
    )
    parser.add_argument(
        "--drop-total-charges",
        action="store_true",
        help="Drop TotalCharges to test collinearity reduction with tenure.",
    )
    args = parser.parse_args(argv)

    cleaned_df = clean_data(load_raw_dataset())
    X, y = separate_features_and_target(cleaned_df)
    splits = create_stratified_splits(X, y)

    pipeline = build_feature_preprocessor(
        include_charge_growth=args.include_charge_growth,
        drop_total_charges=args.drop_total_charges,
    )
    X_train_tx = pipeline.fit_transform(splits.X_train)
    X_val_tx = pipeline.transform(splits.X_val)
    X_test_tx = pipeline.transform(splits.X_test)

    engineered_df = pipeline.named_steps["feature_engineering"].transform(splits.X_train)
    feature_names = list(pipeline.named_steps["preprocessor"].get_feature_names_out())

    print(f"Engineered DataFrame Shape : {engineered_df.shape}")
    print(f"Encoded Matrix Shapes      : train={X_train_tx.shape}, val={X_val_tx.shape}, test={X_test_tx.shape}")
    print(f"Total Encoded Features     : {len(feature_names)}")
    print("\nTraining Split Correlation of Engineered Numeric Flags with Churn:")
    numeric_eng = ["ServiceCount", "HasMultipleServices", "IsMonthToMonth", "HasLongTermContract"]
    if args.include_charge_growth:
        numeric_eng.append("ChargeGrowth")
    print(engineered_df[numeric_eng].corrwith(splits.y_train).round(4).to_string())

    print("\nTraining Split TenureGroup Churn Rate:")
    tg_summary = (
        pd.DataFrame({"TenureGroup": engineered_df["TenureGroup"], "Churn": splits.y_train})
        .groupby("TenureGroup")["Churn"]
        .agg(count="count", churn_rate="mean")
    )
    tg_summary["churn_rate"] = tg_summary["churn_rate"].round(4)
    print(tg_summary.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
