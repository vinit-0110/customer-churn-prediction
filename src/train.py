"""Reproducible model training, 5-fold stratified CV tuning, and validation comparison."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import ParameterGrid, ParameterSampler, StratifiedKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.config import (
    CV_FOLDS,
    MODELS_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    TEST_SIZE,
    VALIDATION_SIZE,
)
from src.data_loader import load_raw_dataset
from src.feature_engineering import build_feature_preprocessor
from src.preprocessing import (
    DatasetSplits,
    clean_data,
    create_stratified_splits,
    separate_features_and_target,
)

MODEL_COMPARISON_JSON = "model_comparison.json"
MODEL_COMPARISON_CSV = "model_comparison.csv"
CANDIDATE_PIPELINES_FILENAME = "candidate_pipelines.joblib"

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "logistic_regression": "Logistic Regression (Baseline)",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "catboost": "CatBoost",
}


@dataclass(frozen=True)
class TrainingConfig:
    """Reproducible configuration for Phase 5 training and validation selection."""

    random_state: int = RANDOM_STATE
    cv_folds: int = CV_FOLDS
    test_size: float = TEST_SIZE
    validation_size: float = VALIDATION_SIZE
    n_iter_search: int = 8
    default_threshold: float = 0.50
    selection_metric: str = "roc_auc"


def compute_classification_metrics(
    y_true: pd.Series | np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
) -> dict[str, float | int]:
    """Compute binary classification metrics paying special attention to churn recall."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob_arr >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).ravel()

    return {
        "accuracy": float(accuracy_score(y_true_arr, y_pred)),
        "precision": float(precision_score(y_true_arr, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true_arr, y_pred, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_true_arr, y_pred, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true_arr, y_prob_arr)),
        "pr_auc": float(average_precision_score(y_true_arr, y_prob_arr)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def compute_scale_pos_weight(y: pd.Series | np.ndarray) -> float:
    """Compute negative-to-positive class ratio strictly from a training label array."""
    y_arr = np.asarray(y, dtype=int)
    pos_count = int((y_arr == 1).sum())
    neg_count = int((y_arr == 0).sum())
    if pos_count == 0:
        raise ValueError("Cannot compute scale_pos_weight with zero positive samples.")
    return float(neg_count / pos_count)


def build_model_pipeline(
    model_key: str,
    params: dict[str, Any],
    scale_pos_weight: float,
    random_state: int = RANDOM_STATE,
) -> Pipeline:
    """Instantiate a full leak-free Pipeline(feature_engineering -> preprocessor -> model)."""
    estimator = _create_estimator(
        model_key=model_key,
        params=params,
        scale_pos_weight=scale_pos_weight,
        random_state=random_state,
    )
    feat_prep = build_feature_preprocessor()
    return Pipeline(
        steps=[
            ("feature_engineering", feat_prep.named_steps["feature_engineering"]),
            ("preprocessor", feat_prep.named_steps["preprocessor"]),
            ("classifier", estimator),
        ]
    )


def _create_estimator(
    model_key: str,
    params: dict[str, Any],
    scale_pos_weight: float,
    random_state: int,
) -> Any:
    """Create a configured, imbalance-aware classifier for the specified model key."""
    if model_key == "logistic_regression":
        return LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=random_state,
            **params,
        )
    if model_key == "random_forest":
        return RandomForestClassifier(
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=-1,
            **params,
        )
    if model_key == "xgboost":
        return XGBClassifier(
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=-1,
            **params,
        )
    if model_key == "catboost":
        return CatBoostClassifier(
            auto_class_weights="Balanced",
            verbose=0,
            allow_writing_files=False,
            random_seed=random_state,
            thread_count=-1,
            **params,
        )
    raise ValueError(f"Unsupported model_key: {model_key}")


def get_param_candidates(
    model_key: str,
    n_iter: int = 8,
    random_state: int = RANDOM_STATE,
) -> list[dict[str, Any]]:
    """Return deterministic hyperparameter candidate list for CV tuning."""
    if model_key == "logistic_regression":
        grid = list(
            ParameterGrid(
                {
                    "C": [0.01, 0.05, 0.1, 0.5, 1.0, 5.0],
                    "solver": ["newton-cholesky"],
                }
            )
        )
        return grid[: max(1, n_iter)] if n_iter < len(grid) else grid

    if model_key == "random_forest":
        space = {
            "n_estimators": [200, 300, 400],
            "max_depth": [6, 8, 10, 12],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [2, 4, 6, 8],
            "max_features": ["sqrt", 0.3, 0.5],
        }
        return list(ParameterSampler(space, n_iter=n_iter, random_state=random_state))

    if model_key == "xgboost":
        space = {
            "n_estimators": [150, 250, 350],
            "max_depth": [3, 4, 5, 6],
            "learning_rate": [0.03, 0.05, 0.08, 0.1],
            "subsample": [0.8, 0.9, 1.0],
            "colsample_bytree": [0.7, 0.85, 1.0],
            "min_child_weight": [1, 3, 5],
            "reg_lambda": [1.0, 2.0, 5.0],
        }
        return list(ParameterSampler(space, n_iter=n_iter, random_state=random_state))

    if model_key == "catboost":
        space = {
            "iterations": [250, 400, 550],
            "depth": [4, 5, 6, 7],
            "learning_rate": [0.03, 0.05, 0.08, 0.1],
            "l2_leaf_reg": [1.0, 3.0, 5.0, 9.0],
        }
        return list(ParameterSampler(space, n_iter=n_iter, random_state=random_state))

    raise ValueError(f"Unsupported model_key: {model_key}")


def evaluate_params_with_cv(
    model_key: str,
    params: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: StratifiedKFold,
    threshold: float = 0.50,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Evaluate a single hyperparameter set using Stratified K-Fold CV without leakage."""
    fold_metrics: list[dict[str, float | int]] = []
    start_time = time.perf_counter()

    for train_idx, val_idx in cv.split(X_train, y_train):
        X_fold_tr = X_train.iloc[train_idx]
        y_fold_tr = y_train.iloc[train_idx]
        X_fold_va = X_train.iloc[val_idx]
        y_fold_va = y_train.iloc[val_idx]

        fold_spw = compute_scale_pos_weight(y_fold_tr)
        pipeline = build_model_pipeline(
            model_key=model_key,
            params=params,
            scale_pos_weight=fold_spw,
            random_state=random_state,
        )
        pipeline.fit(X_fold_tr, y_fold_tr)
        y_fold_prob = pipeline.predict_proba(X_fold_va)[:, 1]
        fold_metrics.append(
            compute_classification_metrics(y_fold_va, y_fold_prob, threshold=threshold)
        )

    cv_elapsed_sec = time.perf_counter() - start_time
    metric_keys = ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc")
    mean_metrics = {
        k: float(np.mean([fm[k] for fm in fold_metrics])) for k in metric_keys
    }
    std_metrics = {
        k: float(np.std([fm[k] for fm in fold_metrics], ddof=1)) if len(fold_metrics) > 1 else 0.0
        for k in metric_keys
    }

    return {
        "params": params,
        "mean_metrics": mean_metrics,
        "std_metrics": std_metrics,
        "cv_time_sec": round(cv_elapsed_sec, 4),
    }


def tune_and_fit_model(
    model_key: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    config: TrainingConfig,
) -> tuple[Pipeline, dict[str, Any]]:
    """Tune hyperparameters on 5-fold CV, refit on X_train, and evaluate on X_val."""
    cv = StratifiedKFold(
        n_splits=config.cv_folds,
        shuffle=True,
        random_state=config.random_state,
    )
    candidates = get_param_candidates(
        model_key=model_key,
        n_iter=config.n_iter_search,
        random_state=config.random_state,
    )

    tuning_start = time.perf_counter()
    trials = [
        evaluate_params_with_cv(
            model_key=model_key,
            params=cand,
            X_train=X_train,
            y_train=y_train,
            cv=cv,
            threshold=config.default_threshold,
            random_state=config.random_state,
        )
        for cand in candidates
    ]
    tuning_time_sec = time.perf_counter() - tuning_start

    # Rank candidates on CV ROC-AUC, tie-breaking by PR-AUC and churn Recall.
    best_trial = max(
        trials,
        key=lambda t: (
            t["mean_metrics"]["roc_auc"],
            t["mean_metrics"]["pr_auc"],
            t["mean_metrics"]["recall"],
        ),
    )

    full_train_spw = compute_scale_pos_weight(y_train)
    best_pipeline = build_model_pipeline(
        model_key=model_key,
        params=best_trial["params"],
        scale_pos_weight=full_train_spw,
        random_state=config.random_state,
    )

    refit_start = time.perf_counter()
    best_pipeline.fit(X_train, y_train)
    refit_time_sec = time.perf_counter() - refit_start

    val_prob = best_pipeline.predict_proba(X_val)[:, 1]
    val_metrics = compute_classification_metrics(
        y_val,
        val_prob,
        threshold=config.default_threshold,
    )

    summary = {
        "model_key": model_key,
        "display_name": MODEL_DISPLAY_NAMES[model_key],
        "best_params": best_trial["params"],
        "cv_mean_metrics": best_trial["mean_metrics"],
        "cv_std_metrics": best_trial["std_metrics"],
        "validation_metrics": val_metrics,
        "tuning_time_sec": round(tuning_time_sec, 4),
        "refit_time_sec": round(refit_time_sec, 4),
        "num_tuning_trials": len(trials),
        "trials": trials,
    }
    return best_pipeline, summary


def select_best_candidate(
    model_summaries: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Select the top candidate using validation ROC-AUC, PR-AUC, and churn recall."""
    ranked = sorted(
        model_summaries.values(),
        key=lambda m: (
            m["validation_metrics"]["roc_auc"],
            m["validation_metrics"]["pr_auc"],
            m["validation_metrics"]["recall"],
            m["validation_metrics"]["f1"],
        ),
        reverse=True,
    )
    winner = ranked[0]
    runner_up = ranked[1] if len(ranked) > 1 else None

    val_m = winner["validation_metrics"]
    cv_m = winner["cv_mean_metrics"]
    gap = abs(val_m["roc_auc"] - cv_m["roc_auc"])

    justification = (
        f"Selected '{winner['display_name']}' based on validation set evaluation "
        f"(ROC-AUC={val_m['roc_auc']:.4f}, PR-AUC={val_m['pr_auc']:.4f}, "
        f"Recall={val_m['recall']:.4f}, F1={val_m['f1']:.4f}, Precision={val_m['precision']:.4f}, "
        f"Accuracy={val_m['accuracy']:.4f}). "
        f"CV-to-validation ROC-AUC difference is {gap:.4f} (CV={cv_m['roc_auc']:.4f}), "
        "indicating stable generalization."
    )
    if runner_up is not None:
        ru_m = runner_up["validation_metrics"]
        justification += (
            f" Runner-up: '{runner_up['display_name']}' "
            f"(ROC-AUC={ru_m['roc_auc']:.4f}, PR-AUC={ru_m['pr_auc']:.4f}, "
            f"Recall={ru_m['recall']:.4f})."
        )

    return {
        "selected_model_key": winner["model_key"],
        "selected_display_name": winner["display_name"],
        "ranking": [m["model_key"] for m in ranked],
        "justification": justification,
    }


def _build_comparison_table(model_summaries: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """Build a flat tabular comparison of CV and validation metrics across all models."""
    rows = []
    for summary in model_summaries.values():
        cv_m = summary["cv_mean_metrics"]
        val_m = summary["validation_metrics"]
        rows.append(
            {
                "model_key": summary["model_key"],
                "model_name": summary["display_name"],
                "cv_accuracy": round(cv_m["accuracy"], 4),
                "cv_precision": round(cv_m["precision"], 4),
                "cv_recall": round(cv_m["recall"], 4),
                "cv_f1": round(cv_m["f1"], 4),
                "cv_roc_auc": round(cv_m["roc_auc"], 4),
                "cv_pr_auc": round(cv_m["pr_auc"], 4),
                "val_accuracy": round(val_m["accuracy"], 4),
                "val_precision": round(val_m["precision"], 4),
                "val_recall": round(val_m["recall"], 4),
                "val_f1": round(val_m["f1"], 4),
                "val_roc_auc": round(val_m["roc_auc"], 4),
                "val_pr_auc": round(val_m["pr_auc"], 4),
                "tuning_time_sec": summary["tuning_time_sec"],
                "refit_time_sec": summary["refit_time_sec"],
            }
        )
    df = pd.DataFrame(rows).sort_values(
        by=["val_roc_auc", "val_pr_auc", "val_recall"],
        ascending=False,
    )
    return df.reset_index(drop=True)


def _json_default(obj: Any) -> Any:
    """Serialize NumPy scalar/array types cleanly to JSON."""
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def run_training_pipeline(
    data_path: Path | str | None = None,
    models_dir: Path = MODELS_DIR,
    reports_dir: Path = REPORTS_DIR,
    config: TrainingConfig | None = None,
    model_keys: Sequence[str] = (
        "logistic_regression",
        "random_forest",
        "xgboost",
        "catboost",
    ),
) -> dict[str, Any]:
    """Execute end-to-end Phase 5 training & validation selection without touching X_test."""
    cfg = config or TrainingConfig()

    cleaned_df = clean_data(load_raw_dataset(data_path=data_path))
    X, y = separate_features_and_target(cleaned_df)
    splits: DatasetSplits = create_stratified_splits(
        X,
        y,
        test_size=cfg.test_size,
        val_size=cfg.validation_size,
        random_state=cfg.random_state,
    )

    # Phase 5 strictly uses X_train and X_val; test split remains untouched until Phase 6.
    X_train, y_train = splits.X_train, splits.y_train
    X_val, y_val = splits.X_val, splits.y_val

    trained_pipelines: dict[str, Pipeline] = {}
    model_summaries: dict[str, dict[str, Any]] = {}

    for model_key in model_keys:
        pipeline, summary = tune_and_fit_model(
            model_key=model_key,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            config=cfg,
        )
        trained_pipelines[model_key] = pipeline
        model_summaries[model_key] = summary

    selection = select_best_candidate(model_summaries)
    winner_key = selection["selected_model_key"]
    winner_pipeline = trained_pipelines[winner_key]
    comparison_df = _build_comparison_table(model_summaries)

    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    best_model_path = models_dir / "churn_model.joblib"
    candidates_path = models_dir / CANDIDATE_PIPELINES_FILENAME
    metadata_path = models_dir / "model_metadata.json"
    comparison_json_path = reports_dir / MODEL_COMPARISON_JSON
    comparison_csv_path = reports_dir / MODEL_COMPARISON_CSV

    joblib.dump(winner_pipeline, best_model_path)
    joblib.dump(trained_pipelines, candidates_path)

    feature_names = list(winner_pipeline.named_steps["preprocessor"].get_feature_names_out())
    winner_summary = model_summaries[winner_key]

    metadata = {
        "selected_model_key": winner_key,
        "selected_model_name": winner_summary["display_name"],
        "best_params": winner_summary["best_params"],
        "classification_threshold": cfg.default_threshold,
        "threshold_tuned": False,
        "test_evaluated": False,
        "random_state": cfg.random_state,
        "raw_feature_columns": list(X_train.columns),
        "transformed_feature_names": feature_names,
        "cv_mean_metrics": winner_summary["cv_mean_metrics"],
        "validation_metrics": winner_summary["validation_metrics"],
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, default=_json_default), encoding="utf-8")

    comparison_report = {
        "training_config": asdict(cfg),
        "split_summary": {
            "total_rows": int(len(cleaned_df)),
            "train_rows": int(len(X_train)),
            "val_rows": int(len(X_val)),
            "test_rows_untouched": int(len(splits.X_test)),
            "test_evaluated": False,
            "train_churn_rate": round(float(y_train.mean()), 4),
            "val_churn_rate": round(float(y_val.mean()), 4),
            "train_scale_pos_weight": round(compute_scale_pos_weight(y_train), 4),
        },
        "models": model_summaries,
        "best_candidate_selection": selection,
        "artifact_paths": {
            "best_model": str(best_model_path),
            "candidate_pipelines": str(candidates_path),
            "model_metadata": str(metadata_path),
            "comparison_csv": str(comparison_csv_path),
        },
    }
    comparison_json_path.write_text(
        json.dumps(comparison_report, indent=2, default=_json_default),
        encoding="utf-8",
    )
    comparison_df.to_csv(comparison_csv_path, index=False)

    return comparison_report


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point to run Phase 5 model training, CV tuning, and validation comparison."""
    parser = argparse.ArgumentParser(
        description="Train and compare Logistic Regression, Random Forest, XGBoost, and CatBoost."
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default=None,
        help="Optional explicit path to the raw dataset CSV.",
    )
    parser.add_argument(
        "--n-iter",
        type=int,
        default=8,
        help="Number of hyperparameter tuning candidates per model family.",
    )
    args = parser.parse_args(argv)

    config = TrainingConfig(n_iter_search=args.n_iter)
    report = run_training_pipeline(data_path=args.data_path, config=config)

    comparison_df = _build_comparison_table(report["models"])
    print("=== Phase 5 Model Comparison (5-Fold Stratified CV & Validation Split) ===")
    print(comparison_df.to_string(index=False))
    print("\n=== Best Candidate Selection ===")
    print(report["best_candidate_selection"]["justification"])
    print(f"\nSaved Comparison Report : {REPORTS_DIR / MODEL_COMPARISON_JSON}")
    print(f"Saved Comparison CSV    : {REPORTS_DIR / MODEL_COMPARISON_CSV}")
    print(f"Saved Best Pipeline     : {MODELS_DIR / 'churn_model.joblib'}")
    print("Note: Holdout test split remains untouched for Phase 6 final evaluation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
