"""Unit and integration tests for Phase 3 Exploratory Data Analysis and notebook outputs."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.config import EXPECTED_COLUMNS, FIGURES_DIR, NOTEBOOKS_DIR, RAW_DATA_DIR
from src.data_loader import DatasetNotFoundError, resolve_dataset_path
from src.eda import (
    compute_eda_summary,
    generate_all_eda_figures,
    prepare_eda_dataframe,
)

EXPECTED_FIGURE_FILES = (
    "01_churn_distribution.png",
    "02_numerical_distributions.png",
    "03_correlation_heatmap.png",
    "04_contract_and_payment_churn.png",
    "05_internet_security_support_churn.png",
    "06_tenure_and_charges_comparison.png",
    "07_customer_segmentation.png",
    "08_interactive_churn_segmentation.html",
)


def _sample_eda_fixture_df() -> pd.DataFrame:
    """Create a small multi-segment Telco fixture covering all Contract x Internet groups."""
    contracts = ["Month-to-month", "One year", "Two year"]
    internets = ["Fiber optic", "DSL", "No"]
    payments = [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    rows = []
    idx = 0
    for contract in contracts:
        for internet in internets:
            for churn in ("No", "Yes"):
                idx += 1
                has_net = internet != "No"
                rows.append(
                    {
                        "customerID": f"EDA-{idx:04d}",
                        "gender": "Female" if idx % 2 == 0 else "Male",
                        "SeniorCitizen": 1 if idx % 3 == 0 else 0,
                        "Partner": "Yes" if idx % 2 == 0 else "No",
                        "Dependents": "No" if idx % 2 == 0 else "Yes",
                        "tenure": 6 if churn == "Yes" else (30 if contract == "One year" else 55),
                        "PhoneService": "Yes",
                        "MultipleLines": "Yes" if idx % 2 == 0 else "No",
                        "InternetService": internet,
                        "OnlineSecurity": "No" if not has_net else ("No" if churn == "Yes" else "Yes"),
                        "OnlineBackup": "No internet service" if not has_net else "Yes",
                        "DeviceProtection": "No internet service" if not has_net else "No",
                        "TechSupport": "No internet service" if not has_net else ("No" if churn == "Yes" else "Yes"),
                        "StreamingTV": "No internet service" if not has_net else "Yes",
                        "StreamingMovies": "No internet service" if not has_net else "No",
                        "Contract": contract,
                        "PaperlessBilling": "Yes" if churn == "Yes" else "No",
                        "PaymentMethod": payments[idx % len(payments)],
                        "MonthlyCharges": 85.0 if internet == "Fiber optic" else (55.0 if internet == "DSL" else 21.0),
                        "TotalCharges": str((idx + 1) * 120.0),
                        "Churn": churn,
                    }
                )
    return pd.DataFrame(rows, columns=list(EXPECTED_COLUMNS))


def _raw_csv_available() -> bool:
    try:
        resolve_dataset_path(raw_dir=RAW_DATA_DIR)
        return True
    except DatasetNotFoundError:
        return False


def test_compute_eda_summary_metrics() -> None:
    """Verify summary counts, churn rate math, and required grouping breakdowns."""
    eda_df = prepare_eda_dataframe(_sample_eda_fixture_df())
    summary = compute_eda_summary(eda_df)

    assert summary.total_customers == 18
    assert summary.churned_customers == 9
    assert summary.retained_customers == 9
    assert summary.churn_rate == pytest.approx(0.5)
    assert summary.retention_rate == pytest.approx(0.5)

    for key in ("Contract", "PaymentMethod", "InternetService", "OnlineSecurity", "TechSupport", "gender", "SeniorCitizen"):
        assert key in summary.categorical_breakdowns
        assert summary.categorical_breakdowns[key]["customers"].sum() == 18

    assert summary.correlation_matrix.loc["ChurnFlag", "ChurnFlag"] == pytest.approx(1.0)
    assert len(summary.contract_internet_matrix) == 9


def test_generate_all_eda_figures_writes_nonempty_files(tmp_path: Path) -> None:
    """Verify Matplotlib, Seaborn, and Plotly figures are generated cleanly."""
    results = generate_all_eda_figures(df=_sample_eda_fixture_df(), output_dir=tmp_path)

    assert len(results.saved_figures) == len(EXPECTED_FIGURE_FILES)
    for filename in EXPECTED_FIGURE_FILES:
        file_path = tmp_path / filename
        assert file_path.is_file(), f"Missing generated EDA figure: {file_path}"
        assert file_path.stat().st_size > 1000, f"Figure appears empty: {file_path}"


@pytest.mark.skipif(not _raw_csv_available(), reason="Raw IBM Telco CSV not present in data/raw/")
def test_real_eda_figures_and_executed_notebook() -> None:
    """Verify all Phase 3 figures and executed EDA notebook exist with zero errors."""
    for filename in EXPECTED_FIGURE_FILES:
        fig_path = FIGURES_DIR / filename
        assert fig_path.is_file(), f"Missing saved report figure: {fig_path}"
        assert fig_path.stat().st_size > 1000

    nb_path = NOTEBOOKS_DIR / "exploratory_analysis.ipynb"
    assert nb_path.is_file(), f"Missing notebook: {nb_path}"

    nb_data = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = [c for c in nb_data.get("cells", []) if c.get("cell_type") == "code"]
    assert len(code_cells) >= 6

    for idx, cell in enumerate(code_cells):
        assert cell.get("execution_count") is not None, f"Code cell {idx} was not executed"
        errors = [out for out in cell.get("outputs", []) if out.get("output_type") == "error"]
        assert not errors, f"Code cell {idx} produced runtime error: {errors}"
