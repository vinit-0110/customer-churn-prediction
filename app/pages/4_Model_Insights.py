"""Model performance, multi-model comparison, and SHAP explainability page."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.components.charts import render_feature_importance, render_model_comparison
from app.components.metrics import (
    apply_saas_theme,
    load_csv_artifact,
    load_json_artifact,
    render_sidebar_brand,
)
from src.config import (
    EVALUATION_REPORT_PATH,
    FIGURES_DIR,
    MODEL_METADATA_PATH,
    MODEL_PATH,
    REPORTS_DIR,
)

st.set_page_config(
    page_title="Model Insights | ChurnIQ",
    page_icon="🧠",
    layout="wide",
)

apply_saas_theme()
render_sidebar_brand()


def display_image(path: Path, caption: str) -> None:
    """Display a generated report image when available."""
    if path.is_file():
        st.image(str(path), caption=caption, use_container_width=True)
    else:
        st.info(f"`{path.name}` has not been generated yet.")


st.title("🧠 Model Insights & Explainable AI")
st.caption(
    "Inspect evaluated model performance, multi-algorithm validation comparisons, "
    "decision threshold tuning, and SHAP global and customer-level explanations."
)

metadata = load_json_artifact(MODEL_METADATA_PATH)
evaluation = load_json_artifact(EVALUATION_REPORT_PATH)
comparison_json = load_json_artifact(REPORTS_DIR / "model_comparison.json")
comparison_df = load_csv_artifact(REPORTS_DIR / "model_comparison.csv")
global_shap_df = load_csv_artifact(REPORTS_DIR / "shap_global_importance.csv")
customer_shap_df = load_csv_artifact(REPORTS_DIR / "shap_customer_explanations.csv")

if not MODEL_PATH.exists():
    st.warning("Trained model (`models/churn_model.joblib`) not found. Run `python -m src.train`.")
if not evaluation:
    st.warning("Evaluation report not found. Run `python -m src.evaluate`.")

# -------------------- Selected Model Overview --------------------
st.subheader("1. Selected Production Model & Threshold")
selected_model = metadata.get("selected_model_name", evaluation.get("selected_model", "Unavailable"))
threshold = float(metadata.get("classification_threshold", 0.50))
opt_info = evaluation.get("threshold_optimization", {})

c1, c2, c3 = st.columns(3)
c1.metric("Selected Algorithm", str(selected_model))
c2.metric("Optimized Decision Threshold", f"{threshold:.4f}")
c3.metric(
    "Validation F1 at Threshold",
    f"{float(opt_info.get('validation_f1', 0)):.4f}" if opt_info else "N/A",
)

selection_info = comparison_json.get("best_candidate_selection", {})
if selection_info.get("justification"):
    st.info(f"**Selection Justification:** {selection_info['justification']}")

# -------------------- Final Holdout Test Performance --------------------
st.divider()
st.subheader("2. Final Holdout Test Performance")
test_metrics = evaluation.get("test_metrics", {})

if test_metrics:
    m1, m2, m3 = st.columns(3)
    m1.metric("Accuracy", f"{test_metrics.get('accuracy', 0):.2%}")
    m2.metric("Precision (Churn)", f"{test_metrics.get('precision', 0):.2%}")
    m3.metric("Recall (Churn)", f"{test_metrics.get('recall', 0):.2%}")

    m4, m5, m6 = st.columns(3)
    m4.metric("F1-Score", f"{test_metrics.get('f1', 0):.4f}")
    m5.metric("ROC-AUC", f"{test_metrics.get('roc_auc', 0):.4f}")
    m6.metric("PR-AUC", f"{test_metrics.get('pr_auc', 0):.4f}")
else:
    st.info("Holdout test metrics will populate after running `python -m src.evaluate`.")

# -------------------- Multi-Model Comparison --------------------
st.divider()
st.subheader("3. Multi-Model Benchmark Comparison (5-Fold CV & Validation Split)")

if not comparison_df.empty:
    metric_options = [
        col
        for col in (
            "val_roc_auc",
            "val_pr_auc",
            "val_recall",
            "val_f1",
            "val_precision",
            "val_accuracy",
            "cv_roc_auc",
            "cv_pr_auc",
            "cv_recall",
            "cv_f1",
        )
        if col in comparison_df.columns
    ]
    selected_metric = st.selectbox(
        "Comparison Metric",
        options=metric_options,
        index=0,
        format_func=lambda m: m.replace("_", " ").upper(),
    )
    render_model_comparison(comparison_df, metric=selected_metric)
    st.dataframe(comparison_df, use_container_width=True, hide_index=True)
else:
    st.info("Model comparison data is unavailable. Run `python -m src.train` first.")

# -------------------- Diagnostic Curves & Confusion Matrix --------------------
st.divider()
st.subheader("4. Evaluation Curves & Confusion Matrix")

fig_c1, fig_c2, fig_c3 = st.columns(3)
with fig_c1:
    display_image(FIGURES_DIR / "09_confusion_matrix.png", "Test Set Confusion Matrix")
with fig_c2:
    display_image(FIGURES_DIR / "10_roc_curve.png", "Test Set ROC Curve")
with fig_c3:
    display_image(FIGURES_DIR / "11_precision_recall_curve.png", "Test Set Precision-Recall Curve")

# -------------------- Global SHAP Explainability --------------------
st.divider()
st.subheader("5. Global SHAP Explainability")
st.write(
    "SHAP values decompose how each model feature shifts predicted churn risk relative to the "
    "training background expectation. **Note:** SHAP reflects model behavior and statistical "
    "associations — it does not prove real-world causation."
)

shap_left, shap_right = st.columns(2)
with shap_left:
    display_image(FIGURES_DIR / "12_shap_summary.png", "SHAP Beeswarm Summary Plot")
with shap_right:
    display_image(FIGURES_DIR / "13_shap_feature_importance.png", "Top 20 Global SHAP Importance")

if not global_shap_df.empty:
    render_feature_importance(global_shap_df, top_n=15)

    if {"feature", "mean_shap", "mean_absolute_shap"}.issubset(global_shap_df.columns):
        inc_col, dec_col = st.columns(2)
        with inc_col:
            st.markdown("**Top Churn-Increasing Features (Avg Positive Association)**")
            if "typical_direction" in global_shap_df.columns:
                inc_df = global_shap_df[
                    global_shap_df["typical_direction"].str.contains("increase", case=False, na=False)
                ].head(8)
            else:
                inc_df = global_shap_df[global_shap_df["mean_shap"] > 0].head(8)
            st.dataframe(inc_df, use_container_width=True, hide_index=True)

        with dec_col:
            st.markdown("**Top Churn-Decreasing Features (Avg Protective Association)**")
            if "typical_direction" in global_shap_df.columns:
                dec_df = global_shap_df[
                    global_shap_df["typical_direction"].str.contains("decrease", case=False, na=False)
                ].head(8)
            else:
                dec_df = global_shap_df[global_shap_df["mean_shap"] < 0].head(8)
            st.dataframe(dec_df, use_container_width=True, hide_index=True)

    with st.expander("Full Global SHAP Feature Importance Table"):
        st.dataframe(global_shap_df, use_container_width=True, hide_index=True)
else:
    st.info("Global SHAP report is unavailable. Run `python -m src.explainability` first.")

# -------------------- Customer-Level Local Explanations --------------------
st.divider()
st.subheader("6. Customer-Level SHAP Explanations")

if not customer_shap_df.empty and {"customer_id", "feature_name", "shap_contribution"}.issubset(
    customer_shap_df.columns
):
    unique_customers = (
        customer_shap_df[
            ["customer_id", "churn_probability", "predicted_label"]
        ]
        .drop_duplicates(subset=["customer_id"])
        .reset_index(drop=True)
    )

    selected_idx = st.selectbox(
        "Inspect Customer Explanation",
        options=range(len(unique_customers)),
        format_func=lambda idx: (
            f"{unique_customers.iloc[idx]['customer_id']} "
            f"(Prob: {unique_customers.iloc[idx]['churn_probability']:.1%}, "
            f"Pred: {unique_customers.iloc[idx]['predicted_label']})"
        ),
    )
    selected_cust_id = str(unique_customers.iloc[selected_idx]["customer_id"])
    cust_rows = customer_shap_df[
        customer_shap_df["customer_id"].astype(str) == selected_cust_id
    ].copy()

    header_row = cust_rows.iloc[0]
    cm1, cm2, cm3 = st.columns(3)
    cm1.metric("Customer ID", selected_cust_id)
    cm2.metric("Predicted Churn Probability", f"{float(header_row['churn_probability']):.1%}")
    cm3.metric("Predicted Outcome", str(header_row["predicted_label"]))

    cust_plot = cust_rows.sort_values("shap_contribution", ascending=True)
    fig_local = px.bar(
        cust_plot,
        x="shap_contribution",
        y="feature_name",
        color="impact_direction",
        color_discrete_map={
            "Increases churn risk": "#DC2626",
            "Decreases churn risk": "#2563EB",
        },
        orientation="h",
        hover_data={"feature_value": True, "shap_contribution": ":.4f"},
        title=f"Local SHAP Feature Contributions — Customer {selected_cust_id}",
    )
    fig_local.update_layout(
        template="plotly_white",
        xaxis_title="SHAP Contribution",
        yaxis_title="",
        legend_title="Impact",
    )
    st.plotly_chart(fig_local, use_container_width=True)

    st.dataframe(cust_rows, use_container_width=True, hide_index=True)

    with st.expander("Browse All Customer-Level SHAP Rows"):
        st.dataframe(customer_shap_df, use_container_width=True, hide_index=True)
else:
    st.info(
        "Customer-level SHAP explanations are unavailable. "
        "Run `python -m src.explainability` first."
    )

# -------------------- Classification Report --------------------
classification_report_data = evaluation.get("test_classification_report", {})
if classification_report_data:
    st.divider()
    st.subheader("7. Detailed Holdout Classification Report")
    report_df = pd.DataFrame(classification_report_data).transpose()
    st.dataframe(report_df, use_container_width=True)

st.caption(
    "All metrics are computed strictly from evaluated model artifacts. "
    "SHAP values explain model behavior rather than causal relationships."
)
