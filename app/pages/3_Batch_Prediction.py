"""Batch customer churn prediction page with upload-state isolation and validation."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.components.charts import render_risk_distribution
from app.components.metrics import (
    apply_saas_theme,
    compute_upload_signature,
    load_json_artifact,
    reconcile_batch_session_state,
    render_sidebar_brand,
)
from src.config import FEATURE_COLUMNS, MODEL_METADATA_PATH, MODEL_PATH
from src.predict import predict_customers, validate_inference_dataframe

MAX_UPLOAD_MB = 25
MAX_BATCH_ROWS = 50000

st.set_page_config(
    page_title="Batch Prediction | ChurnIQ",
    page_icon="📁",
    layout="wide",
)

apply_saas_theme()
render_sidebar_brand()

st.title("📁 Batch Customer Prediction")
st.caption(
    "Upload a customer CSV file to score churn probabilities, stratify risk levels, "
    "and prioritize high-risk accounts for retention outreach."
)

if not MODEL_PATH.exists() or not MODEL_METADATA_PATH.exists():
    st.error(
        "Trained model artifacts are missing. "
        "Run `python -m src.train` and `python -m src.evaluate` first."
    )
    st.stop()

metadata = load_json_artifact(MODEL_METADATA_PATH)
expected_columns = metadata.get("raw_feature_columns", list(FEATURE_COLUMNS))

st.subheader("1. Upload Customer CSV")
uploaded_file = st.file_uploader(
    "Select a customer CSV file",
    type=["csv"],
    help=(
        f"Requires the {len(expected_columns)} Telco feature columns "
        f"(max {MAX_UPLOAD_MB} MB / {MAX_BATCH_ROWS:,} rows)."
    ),
)

if uploaded_file is None:
    reconcile_batch_session_state(st.session_state, None)
    st.info(
        "Upload a CSV containing customer attributes (`gender`, `SeniorCitizen`, `Partner`, "
        "`Dependents`, `tenure`, `PhoneService`, `MultipleLines`, `InternetService`, "
        "`OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, "
        "`StreamingTV`, `StreamingMovies`, `Contract`, `PaperlessBilling`, "
        "`PaymentMethod`, `MonthlyCharges`, `TotalCharges`, plus optional `customerID`)."
    )
    st.stop()

raw_bytes = uploaded_file.getvalue()
file_size_mb = len(raw_bytes) / (1024 * 1024)
if len(raw_bytes) == 0:
    reconcile_batch_session_state(st.session_state, None)
    st.error("The uploaded CSV file is empty (0 bytes).")
    st.stop()

if file_size_mb > MAX_UPLOAD_MB:
    reconcile_batch_session_state(st.session_state, None)
    st.error(
        f"Uploaded file is {file_size_mb:.2f} MB, exceeding the {MAX_UPLOAD_MB} MB safety limit."
    )
    st.stop()

current_signature = compute_upload_signature(uploaded_file.name, raw_bytes)
file_changed = reconcile_batch_session_state(st.session_state, current_signature)
if file_changed:
    st.info(f"Loaded `{uploaded_file.name}`. Previous batch predictions were cleared.")

try:
    uploaded_file.seek(0)
    customers = pd.read_csv(uploaded_file)
except pd.errors.EmptyDataError:
    st.error("The uploaded CSV contains no parseable data.")
    st.stop()
except pd.errors.ParserError as exc:
    st.error(f"Malformed CSV format: {exc}")
    st.stop()
except UnicodeDecodeError:
    st.error("Unable to decode CSV file as UTF-8 text. Please save as UTF-8 CSV.")
    st.stop()
except Exception as exc:
    st.error(f"Unable to read uploaded CSV: {exc}")
    st.stop()

if customers.empty:
    st.error("The uploaded CSV contains column headers but 0 customer rows.")
    st.stop()

if len(customers) > MAX_BATCH_ROWS:
    st.error(
        f"Uploaded CSV has {len(customers):,} rows, exceeding the {MAX_BATCH_ROWS:,}-row safeguard."
    )
    st.stop()

try:
    validation_summary = validate_inference_dataframe(
        customers,
        expected_columns=expected_columns,
    )
except Exception as exc:
    st.error(f"Input validation failed: {exc}")
    with st.expander("Required Feature Columns"):
        st.code(", ".join(expected_columns))
    st.stop()

st.success(
    f"Validated `{uploaded_file.name}`: **{validation_summary['row_count']:,} customer records** ready for scoring."
)

if validation_summary["duplicate_customer_ids"] > 0:
    st.warning(
        f"Detected **{validation_summary['duplicate_customer_ids']} duplicate `customerID`** entries in the uploaded CSV."
    )

if validation_summary["missing_value_counts"]:
    missing_summary = ", ".join(
        f"{col}: {cnt}" for col, cnt in validation_summary["missing_value_counts"].items()
    )
    st.warning(
        f"Missing values detected ({missing_summary}). The trained preprocessing pipeline will apply training-fitted imputation."
    )

st.subheader("2. Dataset Preview")
st.dataframe(customers.head(10), use_container_width=True, hide_index=True)

with st.expander("Uploaded File Summary"):
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", f"{len(customers):,}")
    c2.metric("Columns", str(len(customers.columns)))
    c3.metric("Duplicate IDs", str(validation_summary["duplicate_customer_ids"]))
    st.write("**Columns detected:**", ", ".join(customers.columns.astype(str)))

st.divider()

if st.button(
    "Generate Batch Predictions",
    type="primary",
    use_container_width=True,
):
    try:
        with st.spinner("Scoring customer records..."):
            predictions = predict_customers(customers)
        st.session_state["batch_predictions"] = predictions
        st.session_state["batch_file_signature"] = current_signature
        st.success("Batch predictions generated successfully.")
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
        st.stop()

# Only display predictions if they strictly match the currently loaded file signature.
if st.session_state.get("batch_file_signature") != current_signature:
    st.stop()

predictions: pd.DataFrame | None = st.session_state.get("batch_predictions")
if predictions is None:
    st.info("Click **Generate Batch Predictions** above to score this dataset.")
    st.stop()

st.subheader("3. Batch Prediction Overview")
total = len(predictions)
churn_predictions = int(predictions["predicted_churn"].sum())
high_risk_count = int((predictions["risk_level"] == "High").sum())
avg_prob = float(predictions["churn_probability"].mean())

m1, m2, m3, m4 = st.columns(4)
m1.metric("Customers Analyzed", f"{total:,}")
m2.metric("Predicted Churners", f"{churn_predictions:,}", f"{churn_predictions / total:.1%} of batch")
m3.metric("High-Risk Customers", f"{high_risk_count:,}", help="Probability >= 65%")
m4.metric("Average Churn Probability", f"{avg_prob:.1%}")

st.divider()

left, right = st.columns(2)
with left:
    render_risk_distribution(predictions)

with right:
    outcome_counts = (
        predictions["predicted_label"]
        .value_counts()
        .reindex(["No", "Yes"], fill_value=0)
        .rename_axis("Predicted Churn")
        .reset_index(name="Customers")
    )
    fig = px.bar(
        outcome_counts,
        x="Predicted Churn",
        y="Customers",
        color="Predicted Churn",
        color_discrete_map={"No": "#2563EB", "Yes": "#DC2626"},
        text="Customers",
        title="Predicted Customer Outcomes (Model Threshold)",
    )
    fig.update_traces(textposition="outside", showlegend=False)
    fig.update_layout(
        template="plotly_white",
        yaxis_range=[0, max(int(outcome_counts["Customers"].max()) * 1.18, 1)],
        margin={"t": 50, "l": 10, "r": 10, "b": 10},
    )
    st.plotly_chart(fig, use_container_width=True)

st.divider()
st.subheader("4. Filter & Sort Customer Predictions")

f_col1, f_col2 = st.columns([2, 1])
with f_col1:
    selected_risk = st.multiselect(
        "Filter by Risk Level",
        options=["High", "Medium", "Low"],
        default=["High", "Medium", "Low"],
    )
with f_col2:
    sort_option = st.selectbox(
        "Sort by Churn Probability",
        options=[
            "Highest probability first",
            "Lowest probability first",
            "Original upload order",
        ],
    )

filtered_predictions = predictions[
    predictions["risk_level"].isin(selected_risk)
].copy()

if sort_option == "Highest probability first":
    filtered_predictions = filtered_predictions.sort_values(
        "churn_probability", ascending=False
    )
elif sort_option == "Lowest probability first":
    filtered_predictions = filtered_predictions.sort_values(
        "churn_probability", ascending=True
    )

st.dataframe(filtered_predictions, use_container_width=True, hide_index=True)
st.caption(f"Showing {len(filtered_predictions):,} of {total:,} customers.")

high_risk_customers = (
    predictions[predictions["risk_level"] == "High"]
    .sort_values("churn_probability", ascending=False)
    .reset_index(drop=True)
)

st.subheader("5. High-Risk Priority Customers (Probability ≥ 65%)")
if high_risk_customers.empty:
    st.info("No High-Risk customers were identified in this batch.")
else:
    st.dataframe(high_risk_customers, use_container_width=True, hide_index=True)

st.divider()
dl_col1, dl_col2 = st.columns(2)
with dl_col1:
    full_csv = filtered_predictions.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Filtered Predictions CSV",
        data=full_csv,
        file_name="churniq_batch_predictions.csv",
        mime="text/csv",
        type="primary",
        use_container_width=True,
    )
with dl_col2:
    if not high_risk_customers.empty:
        hr_csv = high_risk_customers.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download High-Risk Customers CSV",
            data=hr_csv,
            file_name="churniq_high_risk_customers.csv",
            mime="text/csv",
            use_container_width=True,
        )

st.caption(
    "Note: Churn probabilities are model-based estimates, not guaranteed customer outcomes."
)
