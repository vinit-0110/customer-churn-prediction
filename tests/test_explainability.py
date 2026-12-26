"""Unit and integration tests for Phase 7 SHAP explainability."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import FIGURES_DIR, RAW_DATA_DIR, REPORTS_DIR
from src.data_loader import DatasetNotFoundError, resolve_dataset_path
from src.explainability import (
    SHAP_CUSTOMER_EXPLANATIONS_FILENAME,
    SHAP_GLOBAL_IMPORTANCE_FILENAME,
    build_customer_explanations,
    build_global_importance,
    calculate_shap_values,
    explain_single_customer,
    run_explainability,
)
from src.preprocessing import clean_data, create_stratified_splits, separate_features_and_target
from src.train import build_model_pipeline, compute_scale_pos_weight
from tests.test_preprocessing import _sample_telco_rows


def _raw_csv_available() -> bool:
    try:
        resolve_dataset_path(raw_dir=RAW_DATA_DIR)
        return True
    except DatasetNotFoundError:
        return False


@pytest.mark.parametrize(
    ("model_key", "params"),
    [
        ("logistic_regression", {"C": 0.5, "solver": "newton-cholesky"}),
        ("random_forest", {"n_estimators": 15, "max_depth": 4}),
        ("xgboost", {"n_estimators": 15, "max_depth": 3, "learning_rate": 0.1}),
        ("catboost", {"iterations": 20, "depth": 3, "learning_rate": 0.1}),
    ],
)
def test_calculate_shap_values_across_all_four_models(
    model_key: str,
    params: dict[str, object],
) -> None:
    """SHAP values compute cleanly with exact 2D shapes for all 4 model families."""
    df = clean_data(_sample_telco_rows(15))
    X, y = separate_features_and_target(df)
    splits = create_stratified_splits(X, y)

    spw = compute_scale_pos_weight(splits.y_train)
    pipe = build_model_pipeline(model_key, params=params, scale_pos_weight=spw)
    pipe.fit(splits.X_train, splits.y_train)

    bg = splits.X_train.iloc[:10]
    ex = splits.X_val.iloc[:4]
    explanation, shap_vals, display_vals, explainer_used = calculate_shap_values(pipe, bg, ex)

    n_transformed = len(explanation.feature_names)
    assert shap_vals.shape == (4, n_transformed)
    assert display_vals.shape == (4, n_transformed)
    assert np.all(np.isfinite(shap_vals))
    assert explainer_used != ""


def test_build_global_and_customer_explanations_format() -> None:
    """Global and customer explanation tables follow expected ranking and schemas."""
    feature_names = ["tenure", "IsMonthToMonth", "MonthlyCharges"]
    shap_vals = np.array(
        [
            [-0.5, 0.4, 0.1],
            [-0.2, 0.6, -0.3],
        ]
    )
    transformed = np.array(
        [
            [40.0, 1.0, 75.0],
            [10.0, 1.0, 35.0],
        ]
    )

    global_df = build_global_importance(shap_vals, feature_names, transformed)
    assert list(global_df["rank"]) == [1, 2, 3]
    assert global_df.iloc[0]["feature"] == "IsMonthToMonth"
    assert global_df.iloc[0]["mean_absolute_shap"] == pytest.approx(0.5)

    X_ex = pd.DataFrame({"tenure": [40, 10], "IsMonthToMonth": [1, 1], "MonthlyCharges": [75.0, 35.0]})
    display_df = pd.DataFrame(
        {"tenure": ["40", "10"], "IsMonthToMonth": ["Yes (1)", "Yes (1)"], "MonthlyCharges": ["75.00", "35.00"]}
    )
    cust_df = build_customer_explanations(
        X_explain=X_ex,
        display_values=display_df,
        shap_values=shap_vals,
        probabilities=np.array([0.45, 0.72]),
        feature_names=feature_names,
        customer_ids=["C-101", "C-102"],
        threshold=0.60,
        top_n=2,
    )

    assert len(cust_df) == 4
    expected_cols = {
        "customer_id",
        "churn_probability",
        "predicted_churn",
        "predicted_label",
        "decision_threshold",
        "rank",
        "feature_name",
        "feature_value",
        "shap_contribution",
        "impact_direction",
    }
    assert expected_cols.issubset(cust_df.columns)
    c102 = cust_df[cust_df["customer_id"] == "C-102"]
    assert list(c102["predicted_churn"]) == [1, 1]
    assert c102.iloc[0]["feature_name"] == "IsMonthToMonth"
    assert c102.iloc[0]["impact_direction"] == "Increases churn risk"


def test_explain_single_customer_and_graceful_error_handling() -> None:
    """Single-customer SHAP succeeds on valid model and degrades gracefully on invalid input."""
    df = clean_data(_sample_telco_rows(15))
    X, y = separate_features_and_target(df)
    splits = create_stratified_splits(X, y)

    spw = compute_scale_pos_weight(splits.y_train)
    pipe = build_model_pipeline("logistic_regression", {"C": 0.5, "solver": "newton-cholesky"}, spw)
    pipe.fit(splits.X_train, splits.y_train)

    single = splits.X_test.iloc[[0]].copy()
    ok_res = explain_single_customer(pipe, single, background_df=splits.X_train.iloc[:12], top_n=5)
    assert ok_res["available"] is True
    assert len(ok_res["contributions"]) == 5

    bad_res = explain_single_customer(pipe, single.drop(columns=["Contract"]))
    assert bad_res["available"] is False
    assert "reason" in bad_res


def test_run_explainability_end_to_end_tmp(tmp_path: Path) -> None:
    """End-to-end SHAP run saves plots and CSVs cleanly in isolated directories."""
    import joblib
    import json

    raw_df = _sample_telco_rows(30)
    csv_path = tmp_path / "telco.csv"
    raw_df.to_csv(csv_path, index=False)

    cleaned = clean_data(raw_df)
    X, y = separate_features_and_target(cleaned)
    splits = create_stratified_splits(X, y)

    pipe = build_model_pipeline("logistic_regression", {"C": 0.5, "solver": "newton-cholesky"}, 1.0)
    pipe.fit(splits.X_train, splits.y_train)

    model_path = tmp_path / "model.joblib"
    meta_path = tmp_path / "meta.json"
    joblib.dump(pipe, model_path)
    meta_path.write_text(
        json.dumps({"selected_model_name": "Logistic Regression", "classification_threshold": 0.55}),
        encoding="utf-8",
    )

    res = run_explainability(
        data_path=csv_path,
        model_path=model_path,
        metadata_path=meta_path,
        reports_dir=tmp_path / "reports",
        figures_dir=tmp_path / "figures",
        background_path=tmp_path / "bg.joblib",
        background_size=10,
        global_explain_size=10,
        customer_explain_count=5,
        top_n_per_customer=4,
    )

    assert Path(res["global_importance_path"]).is_file()
    assert Path(res["customer_explanations_path"]).is_file()
    assert Path(res["summary_plot_path"]).is_file()
    assert Path(res["importance_plot_path"]).is_file()
    cust_df = pd.read_csv(res["customer_explanations_path"])
    assert len(cust_df) == 20
    assert cust_df["customer_id"].nunique() == 5


@pytest.mark.skipif(not _raw_csv_available(), reason="Raw IBM Telco CSV not present in data/raw/")
def test_real_shap_artifacts_exist_and_nonempty() -> None:
    """Verify all required Phase 7 SHAP outputs exist and follow expected schema."""
    global_csv = REPORTS_DIR / SHAP_GLOBAL_IMPORTANCE_FILENAME
    cust_csv = REPORTS_DIR / SHAP_CUSTOMER_EXPLANATIONS_FILENAME
    summary_png = FIGURES_DIR / "12_shap_summary.png"
    imp_png = FIGURES_DIR / "13_shap_feature_importance.png"

    for path in (global_csv, cust_csv, summary_png, imp_png):
        assert path.is_file(), f"Missing expected SHAP artifact: {path}"
        assert path.stat().st_size > 1000

    g_df = pd.read_csv(global_csv)
    assert {"rank", "feature", "mean_absolute_shap", "mean_shap"}.issubset(g_df.columns)
    assert len(g_df) == 45

    c_df = pd.read_csv(cust_csv)
    assert {
        "customer_id",
        "churn_probability",
        "predicted_churn",
        "feature_name",
        "feature_value",
        "shap_contribution",
        "impact_direction",
    }.issubset(c_df.columns)
    assert len(c_df) >= 100
