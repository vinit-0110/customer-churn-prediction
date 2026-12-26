"""Unit and integration tests for Phase 5 machine learning training pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.config import MODELS_DIR, RAW_DATA_DIR, REPORTS_DIR
from src.data_loader import DatasetNotFoundError, resolve_dataset_path
from src.preprocessing import DatasetSplits, clean_data, create_stratified_splits, separate_features_and_target
from src.train import (
    CANDIDATE_PIPELINES_FILENAME,
    MODEL_COMPARISON_CSV,
    MODEL_COMPARISON_JSON,
    TrainingConfig,
    build_model_pipeline,
    compute_classification_metrics,
    compute_scale_pos_weight,
    run_training_pipeline,
)
from tests.test_preprocessing import _sample_telco_rows


def _raw_csv_available() -> bool:
    try:
        resolve_dataset_path(raw_dir=RAW_DATA_DIR)
        return True
    except DatasetNotFoundError:
        return False


def test_compute_classification_metrics_and_scale_pos_weight() -> None:
    """Verify metric calculations and class imbalance weight computation."""
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.6, 0.4, 0.9])

    metrics = compute_classification_metrics(y_true, y_prob, threshold=0.50)

    assert metrics["tn"] == 1
    assert metrics["fp"] == 1
    assert metrics["fn"] == 1
    assert metrics["tp"] == 1
    assert metrics["accuracy"] == pytest.approx(0.5)
    assert metrics["precision"] == pytest.approx(0.5)
    assert metrics["recall"] == pytest.approx(0.5)
    assert metrics["f1"] == pytest.approx(0.5)
    assert 0.0 <= metrics["roc_auc"] <= 1.0
    assert 0.0 <= metrics["pr_auc"] <= 1.0

    spw = compute_scale_pos_weight(np.array([0, 0, 0, 1]))
    assert spw == pytest.approx(3.0)


@pytest.mark.parametrize(
    ("model_key", "params"),
    [
        ("logistic_regression", {"C": 1.0, "solver": "newton-cholesky"}),
        ("random_forest", {"n_estimators": 15, "max_depth": 4}),
        ("xgboost", {"n_estimators": 15, "max_depth": 3, "learning_rate": 0.1}),
        ("catboost", {"iterations": 20, "depth": 3, "learning_rate": 0.1}),
    ],
)
def test_build_model_pipeline_all_four_models(model_key: str, params: dict[str, object], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """All four model pipelines fit cleanly and output valid probabilities without catboost_info."""
    monkeypatch.chdir(tmp_path)
    df = clean_data(_sample_telco_rows(15))
    X, y = separate_features_and_target(df)
    splits = create_stratified_splits(X, y)

    spw = compute_scale_pos_weight(splits.y_train)
    pipeline = build_model_pipeline(model_key=model_key, params=params, scale_pos_weight=spw)
    pipeline.fit(splits.X_train, splits.y_train)

    probs = pipeline.predict_proba(splits.X_val)[:, 1]
    assert probs.shape == (len(splits.X_val),)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert not (tmp_path / "catboost_info").exists()


def test_training_pipeline_end_to_end_and_untouched_test_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Confirm training runs all 4 models, saves reports/models, and never accesses X_test."""
    df_sample = _sample_telco_rows(30)
    csv_path = tmp_path / "sample_telco.csv"
    df_sample.to_csv(csv_path, index=False)

    models_a = tmp_path / "models_a"
    reports_a = tmp_path / "reports_a"
    cfg = TrainingConfig(random_state=42, cv_folds=2, n_iter_search=1)

    report_a = run_training_pipeline(
        data_path=csv_path,
        models_dir=models_a,
        reports_dir=reports_a,
        config=cfg,
    )

    assert report_a["split_summary"]["test_evaluated"] is False
    assert set(report_a["models"].keys()) == {
        "logistic_regression",
        "random_forest",
        "xgboost",
        "catboost",
    }

    for model_info in report_a["models"].values():
        for metric in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"):
            assert metric in model_info["cv_mean_metrics"]
            assert metric in model_info["validation_metrics"]

    assert (reports_a / MODEL_COMPARISON_JSON).is_file()
    assert (reports_a / MODEL_COMPARISON_CSV).is_file()
    assert (models_a / "churn_model.joblib").is_file()
    assert (models_a / CANDIDATE_PIPELINES_FILENAME).is_file()
    assert (models_a / "model_metadata.json").is_file()

    # Verify strict test-split isolation: corrupt X_test & y_test; results must be identical.
    import src.train as train_mod

    orig_split_fn = train_mod.create_stratified_splits

    def _corrupted_test_splits(*args, **kwargs) -> DatasetSplits:
        splits = orig_split_fn(*args, **kwargs)
        bad_X_test = splits.X_test.copy()
        bad_X_test["MonthlyCharges"] = -999999.0
        bad_y_test = pd.Series(1, index=splits.y_test.index)
        return DatasetSplits(
            X_train=splits.X_train,
            X_val=splits.X_val,
            X_test=bad_X_test,
            y_train=splits.y_train,
            y_val=splits.y_val,
            y_test=bad_y_test,
        )

    monkeypatch.setattr(train_mod, "create_stratified_splits", _corrupted_test_splits)

    models_b = tmp_path / "models_b"
    reports_b = tmp_path / "reports_b"
    report_b = run_training_pipeline(
        data_path=csv_path,
        models_dir=models_b,
        reports_dir=reports_b,
        config=cfg,
    )

    assert report_b["best_candidate_selection"] == report_a["best_candidate_selection"]
    for key in report_a["models"]:
        assert (
            report_b["models"][key]["validation_metrics"]
            == report_a["models"][key]["validation_metrics"]
        )


@pytest.mark.skipif(not _raw_csv_available(), reason="Raw IBM Telco CSV not present in data/raw/")
def test_real_phase5_artifacts_valid_and_loadable() -> None:
    """Verify generated Phase 5 artifacts match schema and reload cleanly."""
    comp_json = REPORTS_DIR / MODEL_COMPARISON_JSON
    comp_csv = REPORTS_DIR / MODEL_COMPARISON_CSV
    model_file = MODELS_DIR / "churn_model.joblib"
    metadata_file = MODELS_DIR / "model_metadata.json"

    assert comp_json.is_file()
    assert comp_csv.is_file()
    assert model_file.is_file()
    assert metadata_file.is_file()

    report = json.loads(comp_json.read_text(encoding="utf-8"))
    assert report["split_summary"]["test_evaluated"] is False
    assert set(report["models"].keys()) == {
        "logistic_regression",
        "random_forest",
        "xgboost",
        "catboost",
    }

    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    assert metadata["selected_model_key"] in report["models"]
    assert len(metadata["transformed_feature_names"]) == 45

    loaded_pipeline = joblib.load(model_file)
    sample_X = clean_data(_sample_telco_rows(2)).drop(columns=["customerID", "Churn"])
    probs = loaded_pipeline.predict_proba(sample_X)[:, 1]
    assert probs.shape == (len(sample_X),)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
