"""Dataset loading and schema validation for the IBM Telco Customer Churn dataset."""

from __future__ import annotations

import argparse
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from src.config import (
    CATEGORICAL_COLUMNS,
    EXPECTED_CATEGORICAL_VALUES,
    EXPECTED_COLUMNS,
    EXPECTED_MIN_ROWS,
    EXPECTED_TARGET_VALUES,
    ID_COLUMN,
    KAGGLE_DATASET_SLUG,
    KAGGLE_DATASET_URL,
    PRIMARY_DATASET_FILENAME,
    RAW_DATA_DIR,
    RAW_DATASET_CANDIDATES,
    TARGET_COLUMN,
)


class DatasetNotFoundError(FileNotFoundError):
    """Raised when the raw Telco Customer Churn CSV cannot be found."""


class DatasetValidationError(ValueError):
    """Raised when the loaded dataset violates critical schema requirements."""


@dataclass
class DatasetValidationReport:
    """Structured report summarizing raw dataset integrity and quality checks."""

    dataset_path: str
    num_rows: int
    num_columns: int
    columns: list[str]
    missing_columns: list[str]
    extra_columns: list[str]
    dtypes: dict[str, str]
    missing_values: dict[str, int]
    blank_string_counts: dict[str, int]
    total_charges_unparseable_count: int
    duplicate_rows: int
    duplicate_customer_ids: int
    unexpected_categorical_values: dict[str, list[str]]
    numeric_anomalies: dict[str, dict[str, int | float]]
    target_distribution: dict[str, int]
    churn_rate: float
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    is_valid: bool = True

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation of the report."""
        return asdict(self)

    def format_summary(self) -> str:
        """Render a readable text summary of the validation results."""
        lines = [
            f"Dataset Path       : {self.dataset_path}",
            f"Status             : {'VALID' if self.is_valid else 'INVALID'}",
            f"Shape              : {self.num_rows} rows x {self.num_columns} columns",
            f"Churn Distribution : {self.target_distribution} (churn rate: {self.churn_rate:.2%})",
            f"Duplicate Rows     : {self.duplicate_rows}",
            f"Duplicate IDs      : {self.duplicate_customer_ids}",
            f"Blank TotalCharges : {self.total_charges_unparseable_count}",
        ]
        if self.missing_columns:
            lines.append(f"Missing Columns    : {self.missing_columns}")
        if self.extra_columns:
            lines.append(f"Extra Columns      : {self.extra_columns}")
        if self.unexpected_categorical_values:
            lines.append(f"Unexpected Cats    : {self.unexpected_categorical_values}")
        if self.numeric_anomalies:
            lines.append(f"Numeric Anomalies  : {self.numeric_anomalies}")
        if self.warnings:
            lines.append("Warnings:")
            lines.extend(f"  - {w}" for w in self.warnings)
        if self.errors:
            lines.append("Errors:")
            lines.extend(f"  - {e}" for e in self.errors)
        return "\n".join(lines)


def get_dataset_download_instructions(target_dir: Path = RAW_DATA_DIR) -> str:
    """Return clear instructions for downloading and placing the Kaggle dataset."""
    expected_path = target_dir / PRIMARY_DATASET_FILENAME
    fallback_path = target_dir / RAW_DATASET_CANDIDATES[1]
    return (
        "IBM Telco Customer Churn dataset was not found.\n\n"
        "Please download the authentic dataset from Kaggle (do not generate synthetic data):\n"
        f"  1. Visit: {KAGGLE_DATASET_URL}\n"
        f"  2. Download the archive and extract '{PRIMARY_DATASET_FILENAME}'.\n"
        f"  3. Place the CSV file at:\n"
        f"       {expected_path}\n"
        f"     (Alternatively, '{fallback_path}' is also recognized.)\n\n"
        "If you have the Kaggle CLI configured with your API credentials, you can also run:\n"
        f"  kaggle datasets download -d {KAGGLE_DATASET_SLUG} -p \"{target_dir}\" --unzip"
    )


def resolve_dataset_path(
    data_path: Path | str | None = None,
    raw_dir: Path = RAW_DATA_DIR,
) -> Path:
    """Resolve the path to the raw Telco CSV file or raise DatasetNotFoundError."""
    if data_path is not None:
        candidate = Path(data_path)
        if candidate.is_file():
            return candidate
        raise DatasetNotFoundError(
            f"Specified dataset file does not exist: {candidate}\n\n"
            f"{get_dataset_download_instructions(raw_dir)}"
        )

    for filename in RAW_DATASET_CANDIDATES:
        candidate = raw_dir / filename
        if candidate.is_file():
            return candidate

    raise DatasetNotFoundError(get_dataset_download_instructions(raw_dir))


def _count_blank_strings(series: pd.Series) -> int:
    """Count non-null entries whose stripped string value is empty."""
    non_null = series.dropna()
    if non_null.empty:
        return 0
    return int(non_null.astype(str).str.strip().eq("").sum())


def _check_numeric_range(
    series: pd.Series,
    col_name: str,
    min_value: float | None = None,
    allowed_values: set[int] | None = None,
) -> dict[str, int | float]:
    """Inspect a numeric-like column for unparseable or out-of-range values."""
    anomalies: dict[str, int | float] = {}
    non_null = series.dropna()
    if non_null.empty:
        return anomalies

    parsed = pd.to_numeric(non_null, errors="coerce")
    unparseable = int(parsed.isna().sum())
    if unparseable > 0:
        anomalies["unparseable_count"] = unparseable

    valid = parsed.dropna()
    if valid.empty:
        return anomalies

    if min_value is not None:
        below_min = int((valid < min_value).sum())
        if below_min > 0:
            anomalies["below_min_count"] = below_min
            anomalies["observed_min"] = float(valid.min())

    if allowed_values is not None:
        invalid_mask = ~valid.isin(list(allowed_values))
        invalid_count = int(invalid_mask.sum())
        if invalid_count > 0:
            anomalies["invalid_value_count"] = invalid_count

    if col_name == "tenure":
        above_max = int((valid > 120).sum())
        if above_max > 0:
            anomalies["above_120_months_count"] = above_max
            anomalies["observed_max"] = float(valid.max())

    return anomalies


def validate_dataset_schema(
    df: pd.DataFrame,
    dataset_path: Path | str = "<in-memory>",
    min_expected_rows: int = EXPECTED_MIN_ROWS,
) -> DatasetValidationReport:
    """Validate structure, dtypes, missingness, duplicates, and domain values."""
    warnings: list[str] = []
    errors: list[str] = []

    columns = [str(col) for col in df.columns]
    missing_columns = [col for col in EXPECTED_COLUMNS if col not in columns]
    extra_columns = [col for col in columns if col not in EXPECTED_COLUMNS]

    num_rows, num_columns = int(df.shape[0]), int(df.shape[1])

    if num_rows == 0:
        errors.append("Dataset contains 0 rows.")
    elif num_rows < min_expected_rows:
        warnings.append(
            f"Dataset has {num_rows} rows, fewer than expected ~7,043 rows "
            f"(minimum threshold: {min_expected_rows})."
        )

    if missing_columns:
        errors.append(f"Missing required columns: {missing_columns}")
    if extra_columns:
        warnings.append(f"Unexpected extra columns present: {extra_columns}")

    dtypes = {str(col): str(dtype) for col, dtype in df.dtypes.items()}
    missing_values = {str(col): int(df[col].isna().sum()) for col in df.columns}

    blank_string_counts: dict[str, int] = {}
    for col in df.columns:
        if pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col]):
            blank_count = _count_blank_strings(df[col])
            if blank_count > 0:
                blank_string_counts[str(col)] = blank_count

    total_charges_unparseable_count = 0
    if "TotalCharges" in df.columns:
        raw_tc = df["TotalCharges"]
        non_null_tc = raw_tc.dropna()
        parsed_tc = pd.to_numeric(non_null_tc, errors="coerce")
        total_charges_unparseable_count = int(parsed_tc.isna().sum())
        if total_charges_unparseable_count > 0:
            warnings.append(
                f"'TotalCharges' contains {total_charges_unparseable_count} non-numeric/blank "
                "entries that must be coerced and imputed during preprocessing."
            )

    duplicate_rows = int(df.duplicated().sum()) if num_rows > 0 else 0
    if duplicate_rows > 0:
        warnings.append(f"Dataset contains {duplicate_rows} exact duplicate rows.")

    duplicate_customer_ids = 0
    if ID_COLUMN in df.columns and num_rows > 0:
        duplicate_customer_ids = int(df[ID_COLUMN].duplicated().sum())
        if duplicate_customer_ids > 0:
            warnings.append(
                f"Column '{ID_COLUMN}' contains {duplicate_customer_ids} duplicate IDs."
            )
        if missing_values.get(ID_COLUMN, 0) > 0:
            errors.append(f"Identifier column '{ID_COLUMN}' contains missing values.")

    unexpected_categorical_values: dict[str, list[str]] = {}
    for col in CATEGORICAL_COLUMNS:
        if col not in df.columns:
            continue
        allowed = EXPECTED_CATEGORICAL_VALUES[col]
        observed = {str(v).strip() for v in df[col].dropna().unique()}
        unexpected = sorted(observed - allowed)
        if unexpected:
            unexpected_categorical_values[col] = unexpected
            warnings.append(f"Column '{col}' has unexpected categorical values: {unexpected}")

    numeric_anomalies: dict[str, dict[str, int | float]] = {}
    if "SeniorCitizen" in df.columns:
        sc_anomalies = _check_numeric_range(
            df["SeniorCitizen"], "SeniorCitizen", allowed_values={0, 1}
        )
        if sc_anomalies:
            numeric_anomalies["SeniorCitizen"] = sc_anomalies
            warnings.append(f"Anomalies in 'SeniorCitizen': {sc_anomalies}")

    for col in ("tenure", "MonthlyCharges", "TotalCharges"):
        if col in df.columns:
            col_anomalies = _check_numeric_range(df[col], col, min_value=0.0)
            if col == "TotalCharges" and "unparseable_count" in col_anomalies:
                # Tracked explicitly via total_charges_unparseable_count
                col_anomalies = {
                    k: v for k, v in col_anomalies.items() if k != "unparseable_count"
                }
            if col_anomalies:
                numeric_anomalies[col] = col_anomalies
                warnings.append(f"Numerical anomalies in '{col}': {col_anomalies}")

    target_distribution: dict[str, int] = {}
    churn_rate = 0.0
    if TARGET_COLUMN in df.columns and num_rows > 0:
        if missing_values.get(TARGET_COLUMN, 0) > 0:
            errors.append(
                f"Target column '{TARGET_COLUMN}' has "
                f"{missing_values[TARGET_COLUMN]} missing values."
            )
        raw_targets = df[TARGET_COLUMN].dropna().astype(str).str.strip()
        observed_targets = set(raw_targets.unique())
        invalid_targets = sorted(observed_targets - EXPECTED_TARGET_VALUES)
        if invalid_targets:
            errors.append(
                f"Target column '{TARGET_COLUMN}' contains invalid values: {invalid_targets}. "
                f"Expected only {sorted(EXPECTED_TARGET_VALUES)}."
            )
        counts = raw_targets.value_counts().to_dict()
        target_distribution = {str(k): int(v) for k, v in counts.items()}
        total_valid_targets = sum(target_distribution.values())
        if total_valid_targets > 0:
            churn_rate = target_distribution.get("Yes", 0) / total_valid_targets
            if churn_rate < 0.35 or churn_rate > 0.65:
                warnings.append(
                    f"Class imbalance detected in '{TARGET_COLUMN}': "
                    f"positive ('Yes') rate is {churn_rate:.2%}."
                )

    is_valid = len(errors) == 0
    return DatasetValidationReport(
        dataset_path=str(dataset_path),
        num_rows=num_rows,
        num_columns=num_columns,
        columns=columns,
        missing_columns=missing_columns,
        extra_columns=extra_columns,
        dtypes=dtypes,
        missing_values=missing_values,
        blank_string_counts=blank_string_counts,
        total_charges_unparseable_count=total_charges_unparseable_count,
        duplicate_rows=duplicate_rows,
        duplicate_customer_ids=duplicate_customer_ids,
        unexpected_categorical_values=unexpected_categorical_values,
        numeric_anomalies=numeric_anomalies,
        target_distribution=target_distribution,
        churn_rate=churn_rate,
        warnings=warnings,
        errors=errors,
        is_valid=is_valid,
    )


def load_and_validate_dataset(
    data_path: Path | str | None = None,
    raise_on_error: bool = True,
) -> tuple[pd.DataFrame, DatasetValidationReport]:
    """Load the Telco CSV dataset and run schema + quality validation."""
    resolved_path = resolve_dataset_path(data_path=data_path)
    df = pd.read_csv(resolved_path)
    report = validate_dataset_schema(df, dataset_path=resolved_path)
    if raise_on_error and not report.is_valid:
        raise DatasetValidationError(
            f"Dataset validation failed for '{resolved_path}':\n"
            + "\n".join(f"  - {err}" for err in report.errors)
        )
    return df, report


def load_raw_dataset(data_path: Path | str | None = None) -> pd.DataFrame:
    """Convenience loader returning a validated raw Telco Customer Churn DataFrame."""
    df, _ = load_and_validate_dataset(data_path=data_path, raise_on_error=True)
    return df


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point to verify dataset availability and schema integrity."""
    parser = argparse.ArgumentParser(
        description="Validate availability and schema of the Telco Customer Churn dataset."
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default=None,
        help="Optional explicit path to the raw CSV file.",
    )
    args = parser.parse_args(argv)

    try:
        _, report = load_and_validate_dataset(data_path=args.data_path, raise_on_error=False)
    except DatasetNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Failed to read dataset: {exc}", file=sys.stderr)
        return 1

    print(report.format_summary())
    return 0 if report.is_valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
