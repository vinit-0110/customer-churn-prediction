"""Customer churn prediction for individual customers and CSV batches."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd

from src.config import (
    FEATURE_COLUMNS,
    MODEL_METADATA_PATH,
    MODEL_PATH,
    RISK_THRESHOLDS,
)
from src.preprocessing import prepare_inference_features

INTERNET_ADDON_COLUMNS: tuple[str, ...] = (
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
)


def load_prediction_artifacts(
    model_path: str | Path = MODEL_PATH,
    metadata_path: str | Path = MODEL_METADATA_PATH,
) -> tuple[Any, dict[str, Any]]:
    """Load the trained model pipeline and its metadata."""
    model_path = Path(model_path)
    metadata_path = Path(metadata_path)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. Run `python -m src.train` first."
        )

    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Model metadata not found at {metadata_path}. Run training first."
        )

    model = joblib.load(model_path)

    with metadata_path.open("r", encoding="utf-8") as file:
        metadata = json.load(file)

    return model, metadata


def classify_risk(probability: float) -> str:
    """Convert churn probability into a documented business risk category.

    Thresholds from src.config.RISK_THRESHOLDS:
    - Low    : probability < 0.35
    - Medium : 0.35 <= probability < 0.65
    - High   : probability >= 0.65
    """
    low_max = RISK_THRESHOLDS["low_max"]
    medium_max = RISK_THRESHOLDS["medium_max"]

    if probability < low_max:
        return "Low"
    if probability < medium_max:
        return "Medium"
    return "High"


def validate_inference_dataframe(
    customers: pd.DataFrame,
    expected_columns: Sequence[str],
) -> dict[str, Any]:
    """Validate batch/single customer DataFrame and summarize data quality checks."""
    if not isinstance(customers, pd.DataFrame):
        raise TypeError("Customer input must be a pandas DataFrame.")
    if customers.empty:
        raise ValueError("The customer DataFrame is empty.")

    missing = [col for col in expected_columns if col not in customers.columns]
    if missing:
        raise ValueError(f"Missing required feature columns for inference: {missing}")

    for col in ("tenure", "MonthlyCharges", "TotalCharges"):
        if col not in customers.columns or col not in expected_columns:
            continue
        raw_series = customers[col]
        stripped = raw_series.where(raw_series.isna(), raw_series.astype(str).str.strip())
        non_blank_mask = stripped.notna() & (stripped != "")
        if non_blank_mask.any():
            parsed = pd.to_numeric(stripped[non_blank_mask], errors="coerce")
            if parsed.isna().any():
                raise ValueError(f"Column '{col}' contains non-numeric values.")
            if (parsed < 0).any():
                raise ValueError(f"Column '{col}' cannot contain negative values.")

    if "SeniorCitizen" in customers.columns and "SeniorCitizen" in expected_columns:
        sc_non_null = customers["SeniorCitizen"].dropna()
        if not sc_non_null.empty:
            sc_parsed = pd.to_numeric(sc_non_null, errors="coerce")
            if sc_parsed.isna().any() or not sc_parsed.isin([0, 1]).all():
                raise ValueError("Column 'SeniorCitizen' must contain only 0 or 1.")

    missing_counts = {
        str(col): int(customers[col].isna().sum())
        for col in expected_columns
        if customers[col].isna().sum() > 0
    }
    duplicate_ids = 0
    if "customerID" in customers.columns:
        duplicate_ids = int(customers["customerID"].dropna().duplicated().sum())

    return {
        "row_count": int(len(customers)),
        "missing_value_counts": missing_counts,
        "duplicate_customer_ids": duplicate_ids,
    }


def validate_customer_consistency(customer: dict[str, Any]) -> list[str]:
    """Check numeric bounds and Telco service-logic rules for a customer record."""
    errors: list[str] = []

    try:
        tenure = float(customer.get("tenure", 0))
    except (TypeError, ValueError):
        errors.append("Tenure must be a valid non-negative number.")
        tenure = -1.0

    try:
        monthly = float(customer.get("MonthlyCharges", 0))
    except (TypeError, ValueError):
        errors.append("Monthly Charges must be a valid positive number.")
        monthly = -1.0

    try:
        total = float(customer.get("TotalCharges", 0))
    except (TypeError, ValueError):
        errors.append("Total Charges must be a valid non-negative number.")
        total = -1.0

    if not np.isfinite(tenure) or tenure < 0 or tenure > 120:
        errors.append("Tenure must be between 0 and 120 months.")
    if not np.isfinite(monthly) or monthly <= 0 or monthly > 1000:
        errors.append("Monthly Charges must be greater than $0 and at most $1,000.")
    if not np.isfinite(total) or total < 0 or total > 100000:
        errors.append("Total Charges must be between $0 and $100,000.")

    if tenure == 0 and total > 0:
        errors.append("Customers with 0 months of tenure should have Total Charges equal to $0.00.")
    if tenure > 0 and monthly > 0 and total == 0:
        errors.append("Customers with tenure > 0 months should have Total Charges greater than $0.00.")

    if customer.get("PhoneService") == "No" and customer.get("MultipleLines") != "No phone service":
        errors.append(
            "When Phone Service is 'No', Multiple Lines must be 'No phone service'."
        )

    if customer.get("InternetService") == "No":
        for addon in INTERNET_ADDON_COLUMNS:
            if customer.get(addon) != "No internet service":
                errors.append(
                    f"When Internet Service is 'No', {addon} must be 'No internet service'."
                )
                break
    elif customer.get("InternetService") in {"DSL", "Fiber optic"}:
        for addon in INTERNET_ADDON_COLUMNS:
            if customer.get(addon) == "No internet service":
                errors.append(
                    f"When Internet Service is '{customer.get('InternetService')}', "
                    f"{addon} cannot be 'No internet service'."
                )
                break

    if customer.get("SeniorCitizen") not in (0, 1):
        errors.append("Senior Citizen must be 0 (No) or 1 (Yes).")

    return errors


def generate_retention_recommendations(
    customer: dict[str, Any],
    risk_level: str,
) -> list[str]:
    """Generate actionable, customer-specific retention suggestions from attributes."""
    actions: list[str] = []

    if customer.get("Contract") == "Month-to-month":
        actions.append(
            "Offer a 1-year or 2-year contract upgrade incentive (e.g., discounted rate or loyalty credit) "
            "to reduce month-to-month attrition exposure."
        )
    if customer.get("tenure", 0) <= 12:
        actions.append(
            "Schedule proactive early-lifecycle onboarding outreach (30/60/90-day check-in), as "
            "customers in their first 12 months show the highest historical churn."
        )
    if customer.get("InternetService") == "Fiber optic":
        missing_protection = [
            col
            for col in ("OnlineSecurity", "TechSupport")
            if customer.get(col) == "No"
        ]
        if missing_protection:
            actions.append(
                f"Bundle discounted {' and '.join(missing_protection)} into the Fiber optic plan "
                "to improve service stickiness and support experience."
            )
    if customer.get("PaymentMethod") == "Electronic check":
        actions.append(
            "Encourage enrollment in automatic bank transfer or credit card billing with a small auto-pay credit."
        )
    if float(customer.get("MonthlyCharges", 0)) >= 75.0:
        actions.append(
            "Conduct a bill optimization review to ensure the customer perceives strong value relative to their monthly spend."
        )

    if not actions:
        if risk_level == "High":
            actions.append(
                "Assign account to a retention specialist for personalized plan and satisfaction outreach."
            )
        elif risk_level == "Medium":
            actions.append(
                "Monitor usage engagement and send a targeted satisfaction check-in or loyalty perk."
            )
        else:
            actions.append(
                "Maintain service quality and include the customer in periodic loyalty appreciation programs."
            )

    return actions


def predict_customers(
    customers: pd.DataFrame,
    model: Any = None,
    metadata: dict[str, Any] | None = None,
    model_path: str | Path = MODEL_PATH,
    metadata_path: str | Path = MODEL_METADATA_PATH,
) -> pd.DataFrame:
    """Predict churn probability, label, and risk category for one or more customers."""
    if not isinstance(customers, pd.DataFrame) or customers.empty:
        raise ValueError("The customer DataFrame is empty.")

    if model is None or metadata is None:
        model, metadata = load_prediction_artifacts(
            model_path=model_path,
            metadata_path=metadata_path,
        )

    expected_columns = metadata.get(
        "raw_feature_columns",
        list(FEATURE_COLUMNS),
    )

    validate_inference_dataframe(customers, expected_columns=expected_columns)

    features = prepare_inference_features(
        customers,
        expected_features=expected_columns,
    )

    threshold = float(metadata.get("classification_threshold", 0.50))
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"Invalid classification threshold in metadata: {threshold}")

    probabilities = np.asarray(model.predict_proba(features)[:, 1], dtype=float)
    predictions = (probabilities >= threshold).astype(int)

    results = pd.DataFrame(index=customers.index)

    if "customerID" in customers.columns:
        results["customerID"] = customers["customerID"].values

    results["churn_probability"] = probabilities
    results["churn_probability_percent"] = (probabilities * 100).round(2)
    results["predicted_churn"] = predictions
    results["predicted_label"] = pd.Series(
        predictions,
        index=customers.index,
    ).map({0: "No", 1: "Yes"})
    results["risk_level"] = [
        classify_risk(float(probability)) for probability in probabilities
    ]
    results["decision_threshold"] = threshold

    return results.reset_index(drop=True)


def predict_single_customer(
    customer: dict[str, Any],
    model: Any = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a churn prediction dictionary for a single customer."""
    customer_df = pd.DataFrame([customer])
    results = predict_customers(
        customer_df,
        model=model,
        metadata=metadata,
    )
    return results.iloc[0].to_dict()


def predict_csv(
    input_path: str | Path,
    output_path: str | Path,
    model: Any = None,
    metadata: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Predict churn for every customer in an input CSV and save the results."""
    input_path = Path(input_path)
    output_path = Path(output_path)

    if not input_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_path}")

    customers = pd.read_csv(input_path)
    predictions = predict_customers(
        customers,
        model=model,
        metadata=metadata,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output_path, index=False)
    return predictions


def main() -> int:
    """Command-line interface for batch customer churn prediction."""
    parser = argparse.ArgumentParser(
        description="Predict customer churn from a CSV file."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to input customer CSV.",
    )
    parser.add_argument(
        "--output",
        default="reports/customer_churn_predictions.csv",
        help="Path to save prediction results.",
    )
    args = parser.parse_args()

    results = predict_csv(
        input_path=args.input,
        output_path=args.output,
    )

    print("\n=== Customer Churn Predictions ===")
    print(f"Customers processed: {len(results)}")
    print("\nRisk distribution:")
    print(results["risk_level"].value_counts().to_string())
    print(f"\nSaved predictions to: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
