
"""Phase 6: Model evaluation, threshold optimization, and reporting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.config import (
    EVALUATION_REPORT_PATH,
    FIGURES_DIR,
    MODELS_DIR,
    MODEL_METADATA_PATH,
    MODEL_PATH,
    RANDOM_STATE,
    REPORTS_DIR,
    TEST_SIZE,
    VALIDATION_SIZE,
)
from src.data_loader import load_raw_dataset
from src.preprocessing import (
    clean_data,
    create_stratified_splits,
    separate_features_and_target,
)


def find_best_threshold(
    y_true: pd.Series | np.ndarray,
    probabilities: np.ndarray,
) -> tuple[float, float]:
    """Choose the threshold maximizing F1 on validation data only."""

    y_true_array = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)

    # Threshold optimization requires both classes.
    if len(np.unique(y_true_array)) < 2:
        return 0.50, 0.0

    precision, recall, thresholds = precision_recall_curve(
        y_true_array,
        probabilities,
    )

    if len(thresholds) == 0:
        return 0.50, 0.0

    f1_values = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-12)
    )

    best_index = int(np.argmax(f1_values))

    return (
        float(thresholds[best_index]),
        float(f1_values[best_index]),
    )

def calculate_metrics(
    y_true: pd.Series | np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Calculate binary classification metrics and confusion matrix values."""

    if not isinstance(threshold, (int, float, np.number)):
        raise TypeError("Threshold must be numeric.")

    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1.")

    y_true_array = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)

    if len(y_true_array) != len(probabilities):
        raise ValueError("Labels and probabilities must have equal lengths.")

    if not np.all(np.isfinite(probabilities)):
        raise ValueError("Probabilities must contain only finite values.")

    if np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("Probabilities must be between 0 and 1.")

    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true_array,
        predictions,
        labels=[0, 1],
    ).ravel()

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true_array, predictions)),
        "precision": float(
            precision_score(y_true_array, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true_array, predictions, zero_division=0)
        ),
        "f1": float(f1_score(y_true_array, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true_array, probabilities)),
        "pr_auc": float(
            average_precision_score(y_true_array, probabilities)
        ),
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
    }

def save_confusion_matrix(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
    output_path: Path,
) -> None:
    """Save the final test confusion matrix."""
    predictions = (probabilities >= threshold).astype(int)
    matrix = confusion_matrix(y_true, predictions, labels=[0, 1])

    fig, ax = plt.subplots(figsize=(7, 5))
    image = ax.imshow(matrix, cmap="Blues")
    ax.figure.colorbar(image, ax=ax)

    ax.set(
        title="Test Set Confusion Matrix",
        xlabel="Predicted Label",
        ylabel="Actual Label",
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["No Churn", "Churn"],
        yticklabels=["No Churn", "Churn"],
    )

    midpoint = matrix.max() / 2.0 if matrix.size else 0.0
    total = int(matrix.sum()) or 1
    for row in range(2):
        for col in range(2):
            val = int(matrix[row, col])
            text_color = "white" if val > midpoint else "#0F172A"
            ax.text(
                col,
                row,
                f"{val:,}\n({val / total:.1%})",
                ha="center",
                va="center",
                color=text_color,
                fontsize=12,
                fontweight="bold",
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_roc_curve(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    output_path: Path,
) -> None:
    """Save ROC curve for the test dataset."""
    false_positive_rate, true_positive_rate, _ = roc_curve(
        y_true,
        probabilities,
    )
    auc = roc_auc_score(y_true, probabilities)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(
        false_positive_rate,
        true_positive_rate,
        label=f"Model ROC-AUC = {auc:.3f}",
    )
    ax.plot([0, 1], [0, 1], linestyle="--", label="Random classifier")
    ax.set(
        title="Test Set ROC Curve",
        xlabel="False Positive Rate",
        ylabel="True Positive Rate",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_precision_recall_curve(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    output_path: Path,
) -> None:
    """Save precision-recall curve for the test dataset."""
    precision, recall, _ = precision_recall_curve(y_true, probabilities)
    average_precision = average_precision_score(y_true, probabilities)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(
        recall,
        precision,
        label=f"Average Precision = {average_precision:.3f}",
    )
    ax.set(
        title="Test Set Precision-Recall Curve",
        xlabel="Recall",
        ylabel="Precision",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_evaluation(
    data_path: str | Path | None = None,
    model_path: str | Path = MODEL_PATH,
    metadata_path: str | Path = MODEL_METADATA_PATH,
    report_path: str | Path = EVALUATION_REPORT_PATH,
    figures_dir: str | Path = FIGURES_DIR,
) -> dict[str, Any]:
    """Tune threshold on validation data and evaluate once on the test set."""
    model_path = Path(model_path)
    metadata_path = Path(metadata_path)
    report_path = Path(report_path)
    figures_dir = Path(figures_dir)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found: {model_path}. Run python -m src.train first."
        )

    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Model metadata not found: {metadata_path}. Run training first."
        )

    model = joblib.load(model_path)

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    cleaned_df = clean_data(load_raw_dataset(data_path=data_path))
    X, y = separate_features_and_target(cleaned_df)

    splits = create_stratified_splits(
        X,
        y,
        test_size=TEST_SIZE,
        val_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
    )

    # Validation data is used only to choose the decision threshold.
    validation_probabilities = model.predict_proba(splits.X_val)[:, 1]

    best_threshold, validation_f1 = find_best_threshold(
        splits.y_val,
        validation_probabilities,
    )

    # The holdout test set is evaluated only after threshold selection.
    test_probabilities = model.predict_proba(splits.X_test)[:, 1]

    test_metrics = calculate_metrics(
        splits.y_test,
        test_probabilities,
        best_threshold,
    )

    predictions = (test_probabilities >= best_threshold).astype(int)

    val_metrics_at_threshold = calculate_metrics(
        splits.y_val,
        validation_probabilities,
        best_threshold,
    )

    report = {
        "selected_model_key": metadata.get("selected_model_key", ""),
        "selected_model": metadata.get("selected_model_name", "Unknown"),
        "threshold_optimization": {
            "method": "Maximum F1 on validation set",
            "threshold": best_threshold,
            "validation_f1": validation_f1,
        },
        "validation_metrics_at_threshold": val_metrics_at_threshold,
        "test_metrics": test_metrics,
        "test_classification_report": classification_report(
            splits.y_test,
            predictions,
            labels=[0, 1],
            target_names=["No Churn", "Churn"],
            output_dict=True,
            zero_division=0,
        ),
        "dataset_summary": {
            "total_rows": int(len(cleaned_df)),
            "validation_rows": int(len(splits.X_val)),
            "test_rows": int(len(splits.X_test)),
            "test_churn_rate": float(splits.y_test.mean()),
        },
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    save_confusion_matrix(
        np.asarray(splits.y_test),
        test_probabilities,
        best_threshold,
        figures_dir / "09_confusion_matrix.png",
    )

    save_roc_curve(
        np.asarray(splits.y_test),
        test_probabilities,
        figures_dir / "10_roc_curve.png",
    )

    save_precision_recall_curve(
        np.asarray(splits.y_test),
        test_probabilities,
        figures_dir / "11_precision_recall_curve.png",
    )

    # Update metadata so prediction and dashboard modules use the tuned threshold.
    metadata["classification_threshold"] = best_threshold
    metadata["threshold_tuned"] = True
    metadata["test_evaluated"] = True
    metadata["test_metrics"] = test_metrics

    metadata_path.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    return report


def main() -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description="Evaluate the trained churn prediction model."
    )
    parser.add_argument(
        "--data-path",
        default=None,
        help="Optional path to the raw dataset CSV.",
    )
    args = parser.parse_args()

    report = run_evaluation(data_path=args.data_path)

    metrics = report["test_metrics"]

    print("\n=== Final Test Set Evaluation ===")
    for key in (
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "pr_auc",
    ):
        print(f"{key.replace('_', ' ').title():<15}: {metrics[key]:.4f}")

    print(f"\nOptimized threshold: {metrics['threshold']:.4f}")
    print(f"Evaluation report: {EVALUATION_REPORT_PATH}")
    print(f"Figures directory: {FIGURES_DIR}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
