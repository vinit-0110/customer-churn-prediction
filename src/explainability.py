"""Phase 7: Global and local SHAP explainability for the churn prediction pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.base import is_classifier
from sklearn.pipeline import Pipeline

from src.config import (
    FIGURES_DIR,
    ID_COLUMN,
    MODEL_METADATA_PATH,
    MODEL_PATH,
    MODELS_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    TEST_SIZE,
    VALIDATION_SIZE,
)
from src.data_loader import load_raw_dataset
from src.preprocessing import (
    clean_data,
    create_stratified_splits,
    prepare_inference_features,
    separate_features_and_target,
)

# Use non-interactive Matplotlib backend when executed outside Jupyter.
import sys

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")

SHAP_BACKGROUND_PATH = MODELS_DIR / "shap_background.joblib"
SHAP_GLOBAL_IMPORTANCE_FILENAME = "shap_global_importance.csv"
SHAP_CUSTOMER_EXPLANATIONS_FILENAME = "shap_customer_explanations.csv"


def load_model_and_data(
    model_path: str | Path = MODEL_PATH,
    metadata_path: str | Path = MODEL_METADATA_PATH,
    data_path: str | Path | None = None,
) -> tuple[Any, dict[str, Any], pd.DataFrame, Any]:
    """Load the trained model, metadata, cleaned dataset, and reproducible splits."""
    model_path = Path(model_path)
    metadata_path = Path(metadata_path)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}. Run `python -m src.train` first."
        )

    model = joblib.load(model_path)
    metadata: dict[str, Any] = {}
    if metadata_path.exists():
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
    return model, metadata, cleaned_df, splits


def _transform_for_estimator(
    model: Any,
    X_raw: pd.DataFrame,
) -> tuple[Any, np.ndarray, list[str], pd.DataFrame]:
    """Extract final estimator, transformed feature matrix, names, and human-readable values."""
    if isinstance(model, Pipeline):
        estimator = model[-1]
        if "feature_engineering" in model.named_steps:
            engineered = model.named_steps["feature_engineering"].transform(X_raw)
        else:
            engineered = X_raw.copy()

        if len(model.steps) > 1:
            transformer = model[:-1]
            X_transformed = np.asarray(transformer.transform(X_raw), dtype=float)
            if "preprocessor" in model.named_steps and hasattr(
                model.named_steps["preprocessor"], "get_feature_names_out"
            ):
                feature_names = [
                    str(name)
                    for name in model.named_steps["preprocessor"].get_feature_names_out()
                ]
            else:
                feature_names = [f"feature_{idx}" for idx in range(X_transformed.shape[1])]
        else:
            X_transformed = np.asarray(X_raw, dtype=float)
            feature_names = [str(c) for c in X_raw.columns]

        display_values = _build_display_values(engineered, X_transformed, feature_names)
        return estimator, X_transformed, feature_names, display_values

    X_transformed = np.asarray(X_raw, dtype=float)
    feature_names = [str(c) for c in X_raw.columns]
    return model, X_transformed, feature_names, X_raw.reset_index(drop=True)


def _build_display_values(
    engineered_df: pd.DataFrame,
    X_transformed: np.ndarray,
    feature_names: list[str],
) -> pd.DataFrame:
    """Create readable feature values matching transformed model feature columns."""
    eng_reset = engineered_df.reset_index(drop=True)
    display_dict: dict[str, list[str]] = {}

    for col_idx, feat in enumerate(feature_names):
        if feat in eng_reset.columns:
            series = eng_reset[feat]
            if feat in ("MonthlyCharges", "TotalCharges"):
                display_dict[feat] = [
                    f"{float(val):.2f}" if pd.notna(val) else "N/A"
                    for val in series
                ]
            elif feat in ("tenure", "ServiceCount"):
                display_dict[feat] = [
                    f"{int(round(float(val)))}" if pd.notna(val) else "N/A"
                    for val in series
                ]
            else:
                display_dict[feat] = [
                    "Yes (1)" if float(val) >= 0.5 else "No (0)"
                    for val in pd.to_numeric(series, errors="coerce").fillna(0)
                ]
        else:
            col_vals = X_transformed[:, col_idx]
            display_dict[feat] = [
                "Yes (1)" if val >= 0.5 else "No (0)" for val in col_vals
            ]

    return pd.DataFrame(display_dict)


def _normalize_shap_array(raw_shap: Any) -> np.ndarray:
    """Normalize SHAP output across binary/list/3D explainer return formats."""
    if isinstance(raw_shap, list):
        arr = np.asarray(raw_shap[-1], dtype=float)
    else:
        arr = np.asarray(raw_shap, dtype=float)

    if arr.ndim == 3:
        # Binary classifiers (e.g. RandomForest) return shape (n_samples, n_features, 2)
        arr = arr[:, :, -1]

    if arr.ndim != 2:
        raise ValueError(f"Unexpected SHAP array shape: {arr.shape}")
    return arr


def _normalize_base_value(expected_value: Any) -> float:
    """Extract scalar positive-class base value from SHAP expected_value."""
    arr = np.asarray(expected_value, dtype=float).ravel()
    if arr.size == 0:
        return 0.0
    return float(arr[-1])


def calculate_shap_values(
    model: Any,
    X_background: pd.DataFrame,
    X_explain: pd.DataFrame,
    max_evaluations: int = 400,
) -> tuple[shap.Explanation, np.ndarray, pd.DataFrame, str]:
    """Compute exact model-specific SHAP values on the transformed feature matrix.

    Uses LinearExplainer for linear models and TreeExplainer for tree ensembles
    (Random Forest, XGBoost, CatBoost), with a documented permutation fallback
    if a model-specific explainer is incompatible.
    """
    estimator, X_bg_tx, feature_names, _ = _transform_for_estimator(model, X_background)
    _, X_ex_tx, _, display_values = _transform_for_estimator(model, X_explain)

    class_name = type(estimator).__name__
    explainer_used = ""
    shap_values: np.ndarray
    base_value = 0.0

    try:
        if hasattr(estimator, "coef_") and hasattr(estimator, "intercept_"):
            explainer_used = f"LinearExplainer ({class_name})"
            explainer = shap.LinearExplainer(estimator, X_bg_tx)
            shap_values = _normalize_shap_array(explainer.shap_values(X_ex_tx))
            base_value = _normalize_base_value(explainer.expected_value)
        elif class_name in {
            "RandomForestClassifier",
            "XGBClassifier",
            "CatBoostClassifier",
            "GradientBoostingClassifier",
            "ExtraTreesClassifier",
        }:
            explainer_used = f"TreeExplainer ({class_name})"
            explainer = shap.TreeExplainer(estimator)
            shap_values = _normalize_shap_array(explainer.shap_values(X_ex_tx))
            base_value = _normalize_base_value(explainer.expected_value)
        else:
            raise TypeError(f"No direct fast SHAP explainer configured for {class_name}")
    except Exception:
        # Documented model-agnostic fallback when specialized explainer is unavailable.
        explainer_used = f"PermutationExplainer fallback ({class_name})"
        if is_classifier(estimator) or hasattr(estimator, "predict_proba"):
            predict_fn = lambda arr: estimator.predict_proba(arr)[:, 1]
        else:
            predict_fn = lambda arr: estimator.predict(arr)

        masker = shap.maskers.Independent(
            X_bg_tx,
            max_samples=min(50, len(X_bg_tx)),
        )
        explainer = shap.Explainer(
            predict_fn,
            masker,
            algorithm="permutation",
            feature_names=feature_names,
        )
        perm_exp = explainer(
            X_ex_tx,
            max_evals=max(max_evaluations, 2 * len(feature_names) + 1),
        )
        shap_values = _normalize_shap_array(perm_exp.values)
        base_value = _normalize_base_value(perm_exp.base_values)

    explanation = shap.Explanation(
        values=shap_values,
        base_values=np.full(shape=(len(X_ex_tx),), fill_value=base_value, dtype=float),
        data=X_ex_tx,
        feature_names=feature_names,
    )
    return explanation, shap_values, display_values, explainer_used


def build_global_importance(
    shap_values: np.ndarray,
    feature_names: Sequence[str],
    transformed_data: np.ndarray | None = None,
) -> pd.DataFrame:
    """Rank features by mean absolute SHAP value and dominant direction."""
    mean_abs = np.abs(shap_values).mean(axis=0)
    mean_signed = shap_values.mean(axis=0)

    directions: list[str] = []
    for idx in range(len(feature_names)):
        if transformed_data is not None and np.std(transformed_data[:, idx]) > 1e-12 and np.std(shap_values[:, idx]) > 1e-12:
            corr = float(np.corrcoef(transformed_data[:, idx], shap_values[:, idx])[0, 1])
            if corr > 0.05:
                directions.append("Higher values increase predicted risk")
            elif corr < -0.05:
                directions.append("Higher values decrease predicted risk")
            else:
                directions.append("Mixed / non-linear impact")
        else:
            directions.append("Mixed / context-dependent")

    importance = pd.DataFrame(
        {
            "feature": list(feature_names),
            "mean_absolute_shap": mean_abs,
            "mean_shap": mean_signed,
            "typical_direction": directions,
        }
    )

    importance = importance.sort_values(
        "mean_absolute_shap",
        ascending=False,
    ).reset_index(drop=True)
    importance.insert(0, "rank", np.arange(1, len(importance) + 1))
    return importance


def save_global_plots(
    explanation: shap.Explanation,
    importance: pd.DataFrame,
    figures_dir: Path,
) -> None:
    """Save readable global SHAP summary beeswarm and feature importance plots."""
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. SHAP beeswarm summary plot
    plt.figure(figsize=(11, 7.5))
    shap.plots.beeswarm(
        explanation,
        max_display=20,
        show=False,
    )
    plt.title(
        "SHAP Summary: Feature Impact on Predicted Churn Risk",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    plt.xlabel("SHAP Value (Impact on Model Output)", fontsize=11)
    plt.tight_layout()
    plt.savefig(
        figures_dir / "12_shap_summary.png",
        dpi=160,
        bbox_inches="tight",
    )
    plt.close()

    # 2. Mean absolute SHAP importance horizontal bar chart
    top_features = importance.head(20).sort_values(
        "mean_absolute_shap",
        ascending=True,
    )
    fig, ax = plt.subplots(figsize=(10.5, 7.5))
    bars = ax.barh(
        top_features["feature"],
        top_features["mean_absolute_shap"],
        color="#2563EB",
        height=0.68,
    )
    max_val = float(top_features["mean_absolute_shap"].max()) if not top_features.empty else 1.0
    ax.set_xlim(0, max_val * 1.18)
    ax.set_title("Top 20 Global Churn Drivers (Mean |SHAP|)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Mean Absolute SHAP Value (Average Magnitude of Contribution)", fontsize=10.5)
    ax.set_ylabel("Model Feature", fontsize=10.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.45)

    for bar, val in zip(bars, top_features["mean_absolute_shap"]):
        ax.text(
            val + max_val * 0.015,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.4f}",
            va="center",
            ha="left",
            fontsize=9,
            color="#1E293B",
        )

    fig.tight_layout()
    fig.savefig(
        figures_dir / "13_shap_feature_importance.png",
        dpi=160,
        bbox_inches="tight",
    )
    plt.close(fig)


def build_customer_explanations(
    X_explain: pd.DataFrame,
    display_values: pd.DataFrame,
    shap_values: np.ndarray,
    probabilities: np.ndarray,
    feature_names: Sequence[str],
    customer_ids: Sequence[str] | None = None,
    threshold: float = 0.50,
    top_n: int = 8,
) -> pd.DataFrame:
    """Build tidy customer-level local SHAP explanations with Customer ID & direction."""
    records: list[dict[str, Any]] = []
    n_features = len(feature_names)
    actual_top_n = min(top_n, n_features)

    for row_idx in range(len(X_explain)):
        cust_id = (
            str(customer_ids[row_idx])
            if customer_ids is not None
            else str(X_explain.index[row_idx])
        )
        prob = float(probabilities[row_idx])
        pred_churn = int(prob >= threshold)
        pred_label = "Yes" if pred_churn == 1 else "No"

        row_shap = shap_values[row_idx]
        abs_order = np.argsort(np.abs(row_shap))[::-1][:actual_top_n]

        for rank_idx, feat_idx in enumerate(abs_order, start=1):
            feat_name = str(feature_names[feat_idx])
            shap_val = float(row_shap[feat_idx])
            feat_val = str(display_values.iloc[row_idx][feat_name])
            direction = (
                "Increases churn risk" if shap_val > 0 else "Decreases churn risk"
            )
            records.append(
                {
                    "customer_id": cust_id,
                    "churn_probability": round(prob, 6),
                    "predicted_churn": pred_churn,
                    "predicted_label": pred_label,
                    "decision_threshold": round(float(threshold), 6),
                    "rank": rank_idx,
                    "feature_name": feat_name,
                    "feature_value": feat_val,
                    "shap_contribution": round(shap_val, 6),
                    "abs_shap_contribution": round(abs(shap_val), 6),
                    "impact_direction": direction,
                }
            )

    return pd.DataFrame(records)


def explain_single_customer(
    model: Any,
    customer_df: pd.DataFrame,
    background_df: pd.DataFrame | None = None,
    background_path: Path = SHAP_BACKGROUND_PATH,
    top_n: int = 8,
) -> dict[str, Any]:
    """Compute real-time local SHAP contributions for a single customer input."""
    try:
        features = prepare_inference_features(customer_df)
        if background_df is None:
            if background_path.is_file():
                background_df = joblib.load(background_path)
            else:
                # Fallback reference if no background artifact was persisted yet (e.g. unit tests)
                background_df = features.copy()

        _, shap_values, display_values, explainer_used = calculate_shap_values(
            model=model,
            X_background=background_df,
            X_explain=features,
        )
        feature_names = list(display_values.columns)
        row_shap = shap_values[0]

        contributions = pd.DataFrame(
            {
                "feature_name": feature_names,
                "feature_value": [str(display_values.iloc[0][f]) for f in feature_names],
                "shap_contribution": row_shap,
                "abs_shap": np.abs(row_shap),
                "impact_direction": [
                    "Increases churn risk" if v > 0 else "Decreases churn risk"
                    for v in row_shap
                ],
            }
        ).sort_values("abs_shap", ascending=False)

        top_df = contributions.head(top_n).reset_index(drop=True)
        return {
            "available": True,
            "explainer_used": explainer_used,
            "contributions": top_df,
            "top_increasing": contributions[contributions["shap_contribution"] > 0]
            .head(5)
            .to_dict(orient="records"),
            "top_decreasing": contributions[contributions["shap_contribution"] < 0]
            .head(5)
            .to_dict(orient="records"),
        }
    except Exception as exc:
        return {
            "available": False,
            "reason": f"SHAP explanation could not be computed: {exc}",
            "contributions": pd.DataFrame(),
            "top_increasing": [],
            "top_decreasing": [],
        }


def run_explainability(
    data_path: str | Path | None = None,
    model_path: str | Path = MODEL_PATH,
    metadata_path: str | Path = MODEL_METADATA_PATH,
    reports_dir: str | Path = REPORTS_DIR,
    figures_dir: str | Path = FIGURES_DIR,
    background_path: str | Path = SHAP_BACKGROUND_PATH,
    background_size: int = 100,
    global_explain_size: int = 300,
    customer_explain_count: int = 100,
    top_n_per_customer: int = 8,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Generate global and customer-level SHAP reports and figures using the final model."""
    reports_dir = Path(reports_dir)
    figures_dir = Path(figures_dir)
    background_path = Path(background_path)

    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    background_path.parent.mkdir(parents=True, exist_ok=True)

    model, metadata, cleaned_df, splits = load_model_and_data(
        model_path=model_path,
        metadata_path=metadata_path,
        data_path=data_path,
    )
    threshold = float(metadata.get("classification_threshold", 0.50))

    # Background strictly from training data (never test set)
    background_df = splits.X_train.sample(
        n=min(background_size, len(splits.X_train)),
        random_state=random_state,
    )
    joblib.dump(background_df, background_path)

    # Global explanation on a representative sample of unseen test records
    explain_global_df = splits.X_test.sample(
        n=min(global_explain_size, len(splits.X_test)),
        random_state=random_state,
    )

    explanation, shap_values, display_values, explainer_used = calculate_shap_values(
        model=model,
        X_background=background_df,
        X_explain=explain_global_df,
    )

    feature_names = list(explanation.feature_names)
    importance = build_global_importance(
        shap_values=shap_values,
        feature_names=feature_names,
        transformed_data=np.asarray(explanation.data, dtype=float),
    )

    importance_path = reports_dir / SHAP_GLOBAL_IMPORTANCE_FILENAME
    importance.to_csv(importance_path, index=False)

    # Customer-level local explanations for the first N sampled customers
    n_cust = min(customer_explain_count, len(explain_global_df))
    cust_slice = explain_global_df.iloc[:n_cust]
    cust_display = display_values.iloc[:n_cust].reset_index(drop=True)
    cust_shap = shap_values[:n_cust]
    cust_probs = model.predict_proba(cust_slice)[:, 1]

    if ID_COLUMN in cleaned_df.columns:
        customer_ids = cleaned_df.loc[cust_slice.index, ID_COLUMN].astype(str).tolist()
    else:
        customer_ids = [str(idx) for idx in cust_slice.index]

    customer_explanations = build_customer_explanations(
        X_explain=cust_slice,
        display_values=cust_display,
        shap_values=cust_shap,
        probabilities=cust_probs,
        feature_names=feature_names,
        customer_ids=customer_ids,
        threshold=threshold,
        top_n=top_n_per_customer,
    )

    customer_path = reports_dir / SHAP_CUSTOMER_EXPLANATIONS_FILENAME
    customer_explanations.to_csv(customer_path, index=False)

    save_global_plots(
        explanation=explanation,
        importance=importance,
        figures_dir=figures_dir,
    )

    return {
        "selected_model": metadata.get("selected_model_name", type(model[-1] if isinstance(model, Pipeline) else model).__name__),
        "explainer_used": explainer_used,
        "decision_threshold": threshold,
        "explained_customers": n_cust,
        "global_sample_size": len(explain_global_df),
        "background_customers": len(background_df),
        "top_features": importance.head(10).to_dict(orient="records"),
        "global_importance_path": str(importance_path),
        "customer_explanations_path": str(customer_path),
        "background_path": str(background_path),
        "summary_plot_path": str(figures_dir / "12_shap_summary.png"),
        "importance_plot_path": str(figures_dir / "13_shap_feature_importance.png"),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point to generate SHAP explainability reports and figures."""
    parser = argparse.ArgumentParser(
        description="Generate global and local SHAP explanations for customer churn predictions."
    )
    parser.add_argument(
        "--data-path",
        default=None,
        help="Optional path to the raw dataset CSV.",
    )
    parser.add_argument(
        "--background-size",
        type=int,
        default=100,
    )
    parser.add_argument(
        "--explain-size",
        type=int,
        default=300,
    )
    parser.add_argument(
        "--customer-count",
        type=int,
        default=100,
    )
    args = parser.parse_args(argv)

    if args.background_size < 1 or args.explain_size < 1 or args.customer_count < 1:
        parser.error("Sample sizes must be positive integers.")

    result = run_explainability(
        data_path=args.data_path,
        background_size=args.background_size,
        global_explain_size=args.explain_size,
        customer_explain_count=args.customer_count,
    )

    print("\n=== SHAP Explainability Results ===")
    print(f"Model Explained      : {result['selected_model']}")
    print(f"Explainer Used       : {result['explainer_used']}")
    print(f"Decision Threshold   : {result['decision_threshold']:.4f}")
    print(f"Global Sample Size   : {result['global_sample_size']}")
    print(f"Customer Explanations: {result['explained_customers']} customers")

    print("\nTop 10 Global Churn Drivers (Mean |SHAP|):")
    for feature in result["top_features"]:
        print(
            f"  {feature['rank']:>2}. {feature['feature']:<35} "
            f"{feature['mean_absolute_shap']:.5f} ({feature['typical_direction']})"
        )

    print("\nSaved artifacts:")
    print(f"  - {result['global_importance_path']}")
    print(f"  - {result['customer_explanations_path']}")
    print(f"  - {result['summary_plot_path']}")
    print(f"  - {result['importance_plot_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
