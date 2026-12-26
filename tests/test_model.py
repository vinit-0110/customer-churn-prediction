
"""Tests for model evaluation and threshold optimization."""

import numpy as np
import pytest

from src.evaluate import (
    calculate_metrics,
    find_best_threshold,
)


@pytest.fixture
def sample_data():
    y_true = np.array([0, 0, 0, 1, 1, 1])
    probabilities = np.array([0.10, 0.20, 0.40, 0.60, 0.80, 0.90])
    return y_true, probabilities


def test_find_best_threshold_returns_valid_threshold(sample_data):
    y_true, probabilities = sample_data

    threshold, validation_f1 = find_best_threshold(
        y_true,
        probabilities,
    )

    assert 0.0 <= threshold <= 1.0
    assert 0.0 <= validation_f1 <= 1.0


def test_find_best_threshold_returns_float(sample_data):
    y_true, probabilities = sample_data

    threshold, validation_f1 = find_best_threshold(
        y_true,
        probabilities,
    )

    assert isinstance(threshold, float)
    assert isinstance(validation_f1, float)


def test_find_best_threshold_handles_single_class():
    y_true = np.array([0, 0, 0, 0])
    probabilities = np.array([0.1, 0.2, 0.3, 0.4])

    threshold, validation_f1 = find_best_threshold(
        y_true,
        probabilities,
    )

    assert threshold == 0.50
    assert validation_f1 == 0.0


def test_calculate_metrics_returns_expected_keys(sample_data):
    y_true, probabilities = sample_data

    metrics = calculate_metrics(
        y_true,
        probabilities,
        threshold=0.50,
    )

    expected = {
        "threshold",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "pr_auc",
        "confusion_matrix",
    }

    assert expected.issubset(metrics.keys())


def test_calculate_metrics_values_are_valid(sample_data):
    y_true, probabilities = sample_data

    metrics = calculate_metrics(
        y_true,
        probabilities,
        threshold=0.50,
    )

    for metric in (
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "pr_auc",
    ):
        assert 0.0 <= metrics[metric] <= 1.0


def test_calculate_metrics_confusion_matrix(sample_data):
    y_true, probabilities = sample_data

    metrics = calculate_metrics(
        y_true,
        probabilities,
        threshold=0.50,
    )

    confusion = metrics["confusion_matrix"]

    assert confusion["true_negative"] == 3
    assert confusion["false_positive"] == 0
    assert confusion["false_negative"] == 0
    assert confusion["true_positive"] == 3


def test_calculate_metrics_perfect_predictions():
    y_true = np.array([0, 0, 1, 1])
    probabilities = np.array([0.05, 0.10, 0.90, 0.95])

    metrics = calculate_metrics(
        y_true,
        probabilities,
        threshold=0.50,
    )

    assert metrics["accuracy"] == pytest.approx(1.0)
    assert metrics["precision"] == pytest.approx(1.0)
    assert metrics["recall"] == pytest.approx(1.0)
    assert metrics["f1"] == pytest.approx(1.0)
    assert metrics["roc_auc"] == pytest.approx(1.0)


def test_calculate_metrics_rejects_invalid_threshold(sample_data):
    y_true, probabilities = sample_data

    # The evaluation function currently accepts numeric thresholds;
    # the caller is responsible for using a threshold in [0, 1].
    with pytest.raises((ValueError, TypeError)):
        calculate_metrics(
            y_true,
            probabilities,
            threshold=float("nan"),
        )


def test_save_evaluation_plots_writes_images(tmp_path):
    from src.evaluate import (
        save_confusion_matrix,
        save_precision_recall_curve,
        save_roc_curve,
    )

    y_true = np.array([0, 0, 1, 1, 0, 1])
    probs = np.array([0.1, 0.3, 0.7, 0.85, 0.2, 0.6])

    cm_path = tmp_path / "cm.png"
    roc_path = tmp_path / "roc.png"
    pr_path = tmp_path / "pr.png"

    save_confusion_matrix(y_true, probs, 0.50, cm_path)
    save_roc_curve(y_true, probs, roc_path)
    save_precision_recall_curve(y_true, probs, pr_path)

    for p in (cm_path, roc_path, pr_path):
        assert p.is_file()
        assert p.stat().st_size > 1000


def test_real_evaluation_report_consistency():
    import json
    from src.config import EVALUATION_REPORT_PATH, MODEL_METADATA_PATH

    if not EVALUATION_REPORT_PATH.is_file() or not MODEL_METADATA_PATH.is_file():
        pytest.skip("Evaluation artifacts not yet generated.")

    report = json.loads(EVALUATION_REPORT_PATH.read_text(encoding="utf-8"))
    metadata = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))

    assert metadata.get("test_evaluated") is True
    assert metadata.get("threshold_tuned") is True
    assert report["threshold_optimization"]["threshold"] == pytest.approx(
        metadata["classification_threshold"]
    )
    for metric in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"):
        assert 0.0 <= report["test_metrics"][metric] <= 1.0
