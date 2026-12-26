"""ChurnIQ — Customer Churn Intelligence main Streamlit entry point."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Make the repository root importable when Streamlit launches this script directly.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.components.charts import render_risk_distribution
from app.components.metrics import (
    apply_saas_theme,
    compute_upload_signature,
    load_csv_artifact,
    load_json_artifact,
    reconcile_batch_session_state,
    render_metric_row,
)
from src.config import (
    EVALUATION_REPORT_PATH,
    FEATURE_COLUMNS,
    MODEL_METADATA_PATH,
    MODEL_PATH,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    REPORTS_DIR,
)
from src.data_loader import DatasetNotFoundError, resolve_dataset_path
from src.predict import predict_customers, validate_inference_dataframe
from src.preprocessing import CLEANED_DATASET_FILENAME

st.set_page_config(
    page_title="ChurnIQ — Customer Churn Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_saas_theme()

# -------------------- Sidebar Navigation --------------------
with st.sidebar:
    st.markdown("## 📊 ChurnIQ")
    st.caption("Customer Churn Intelligence")
    st.divider()

    st.markdown("### Workspace Navigation")
    st.page_link("streamlit_app.py", label="Overview", icon="🏠")

    nav_pages = [
        ("pages/1_Dashboard.py", "Analytics Dashboard", "📈"),
        ("pages/2_Predict.py", "Customer Prediction", "🎯"),
        ("pages/3_Batch_Prediction.py", "Batch Prediction", "📁"),
        ("pages/4_Model_Insights.py", "Model Insights & SHAP", "🧠"),
    ]
    for page_rel, label, icon in nav_pages:
        if (Path(__file__).parent / page_rel).exists():
            st.page_link(page_rel, label=label, icon=icon)

    st.divider()
    st.caption("Python 3.11 • Scikit-learn • XGBoost • CatBoost • SHAP")


# -------------------- Hero Banner --------------------
st.markdown(
    """
    <div class="churniq-hero">
        <h1>ChurnIQ — Customer Churn Intelligence</h1>
        <p>
            End-to-end machine learning platform for telco customer retention:
            monitor observed churn drivers, score individual and batch churn risk,
            and inspect transparent SHAP model explanations.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# -------------------- Artifact & Data Readiness --------------------
evaluation = load_json_artifact(EVALUATION_REPORT_PATH)
metadata = load_json_artifact(MODEL_METADATA_PATH)
comparison_df = load_csv_artifact(REPORTS_DIR / "model_comparison.csv")

dataset_available = False
dataset_msg = ""
try:
    raw_path = resolve_dataset_path(raw_dir=RAW_DATA_DIR)
    dataset_available = True
    dataset_msg = f"Raw dataset detected (`{raw_path.name}`)"
except DatasetNotFoundError:
    cleaned_path = PROCESSED_DATA_DIR / CLEANED_DATASET_FILENAME
    if cleaned_path.is_file():
        dataset_available = True
        dataset_msg = f"Processed dataset detected (`{cleaned_path.name}`)"
    else:
        dataset_msg = "Dataset CSV not found in `data/raw/` or `data/processed/`."

model_ready = MODEL_PATH.exists() and MODEL_METADATA_PATH.exists()
shap_ready = (REPORTS_DIR / "shap_global_importance.csv").is_file() and (
    REPORTS_DIR / "shap_customer_explanations.csv"
).is_file()

status_col1, status_col2, status_col3 = st.columns(3)
with status_col1:
    if model_ready:
        st.success(f"Model Ready: **{metadata.get('selected_model_name', 'Trained Pipeline')}**")
    else:
        st.warning("Model missing. Run `python -m src.train` and `python -m src.evaluate`.")
with status_col2:
    if dataset_available:
        st.success(dataset_msg)
    else:
        st.info(dataset_msg)
with status_col3:
    if shap_ready:
        st.success("SHAP Global & Customer Explanations Ready")
    else:
        st.info("SHAP reports pending. Run `python -m src.explainability`.")


# -------------------- Final Evaluated Model Performance --------------------
st.subheader("Evaluated Model Performance (Holdout Test Set)")
test_metrics = evaluation.get("test_metrics", {})

if test_metrics:
    threshold = float(test_metrics.get("threshold", metadata.get("classification_threshold", 0.50)))
    render_metric_row(
        [
            {"label": "Selected Model", "value": str(metadata.get("selected_model_name", "Model"))},
            {"label": "ROC-AUC", "value": f"{test_metrics.get('roc_auc', 0):.4f}"},
            {"label": "PR-AUC", "value": f"{test_metrics.get('pr_auc', 0):.4f}"},
            {"label": "Churn Recall", "value": f"{test_metrics.get('recall', 0):.1%}"},
            {"label": "F1-Score", "value": f"{test_metrics.get('f1', 0):.4f}"},
            {"label": "Tuned Threshold", "value": f"{threshold:.3f}"},
        ]
    )
else:
    st.info(
        "Evaluation metrics will populate automatically after running `python -m src.evaluate`."
    )


# -------------------- Workspace Modules --------------------
st.divider()
st.subheader("Platform Modules")

card_cols = st.columns(4)
module_cards = [
    (
        "📈 Analytics Dashboard",
        "Inspect observed churn rates across contracts, billing methods, tenure cohorts, and monthly revenue exposure.",
        "pages/1_Dashboard.py",
        "Open Analytics",
    ),
    (
        "🎯 Customer Prediction",
        "Score an individual customer profile with logical consistency checks, local SHAP drivers, and retention actions.",
        "pages/2_Predict.py",
        "Score Customer",
    ),
    (
        "📁 Batch Prediction",
        "Upload a customer CSV with automated schema checks, stale-state clearing, risk filtering, and CSV export.",
        "pages/3_Batch_Prediction.py",
        "Open Batch Scoring",
    ),
    (
        "🧠 Model Insights & SHAP",
        "Compare all 4 ML models, review ROC/PR/confusion curves, and explore global & customer-level SHAP attributions.",
        "pages/4_Model_Insights.py",
        "Inspect Model",
    ),
]

for col, (title, desc, page_path, btn_label) in zip(card_cols, module_cards):
    with col:
        st.markdown(
            f"""
            <div class="churniq-card">
                <h4>{title}</h4>
                <p>{desc}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if (Path(__file__).parent / page_path).exists():
            st.page_link(page_path, label=btn_label)


# -------------------- Model Comparison Snapshot --------------------
if not comparison_df.empty:
    st.divider()
    st.subheader("Trained Model Benchmark Snapshot (Validation Split)")
    display_cols = [
        col
        for col in (
            "model_name",
            "val_roc_auc",
            "val_pr_auc",
            "val_recall",
            "val_precision",
            "val_f1",
            "val_accuracy",
        )
        if col in comparison_df.columns
    ]
    st.dataframe(
        comparison_df[display_cols],
        use_container_width=True,
        hide_index=True,
    )


# -------------------- Quick Batch CSV Scoring --------------------
st.divider()
st.subheader("Quick CSV Churn Scoring")
st.write(
    "Upload a customer CSV directly here for a fast summary, or use the dedicated **Batch Prediction** "
    "page for priority sorting and filtered high-risk exports."
)

quick_file = st.file_uploader(
    "Upload customer CSV",
    type=["csv"],
    key="overview_quick_uploader",
    help="Must include the Telco customer feature columns.",
)

if quick_file is not None:
    raw_bytes = quick_file.getvalue()
    if len(raw_bytes) == 0:
        reconcile_batch_session_state(st.session_state, None)
        st.error("The uploaded CSV file is empty.")
    else:
        sig = compute_upload_signature(f"overview::{quick_file.name}", raw_bytes)
        reconcile_batch_session_state(st.session_state, sig)
        try:
            quick_file.seek(0)
            customers = pd.read_csv(quick_file)
            expected_cols = metadata.get("raw_feature_columns", list(FEATURE_COLUMNS))
            validate_inference_dataframe(customers, expected_columns=expected_cols)

            st.dataframe(customers.head(5), use_container_width=True, hide_index=True)

            if st.button("Run Quick Batch Prediction", type="primary", use_container_width=True):
                if not model_ready:
                    st.error("Model artifacts are missing. Train and evaluate the model first.")
                else:
                    with st.spinner("Scoring uploaded customers..."):
                        preds = predict_customers(customers)
                    st.session_state["batch_predictions"] = preds
                    st.session_state["batch_file_signature"] = sig

            active_preds = (
                st.session_state.get("batch_predictions")
                if st.session_state.get("batch_file_signature") == sig
                else None
            )
            if active_preds is not None:
                c1, c2, c3 = st.columns(3)
                c1.metric("Customers Analyzed", f"{len(active_preds):,}")
                c2.metric("Predicted Churn", f"{int(active_preds['predicted_churn'].sum()):,}")
                c3.metric(
                    "High-Risk Customers",
                    f"{int((active_preds['risk_level'] == 'High').sum()):,}",
                )
                render_risk_distribution(active_preds)
                st.dataframe(active_preds, use_container_width=True, hide_index=True)
                st.download_button(
                    "Download Predictions CSV",
                    data=active_preds.to_csv(index=False).encode("utf-8"),
                    file_name="churniq_quick_predictions.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
        except Exception as exc:
            st.error(f"Unable to process uploaded CSV: {exc}")
else:
    st.info("Upload a customer CSV above or choose a module from the sidebar to begin.")

st.divider()
st.caption("ChurnIQ — Customer Churn Intelligence | Developed by Vinit Gajjar")
