"""Historical customer analytics, segmentation, and financial exposure dashboard."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.components.charts import render_churn_distribution, render_customer_segmentation
from app.components.metrics import CHURN_COLOR_MAP, apply_saas_theme, render_sidebar_brand
from src.config import PROCESSED_DATA_DIR, RAW_DATA_DIR
from src.data_loader import DatasetNotFoundError, resolve_dataset_path
from src.preprocessing import CLEANED_DATASET_FILENAME, clean_data

st.set_page_config(
    page_title="Analytics Dashboard | ChurnIQ",
    page_icon="📈",
    layout="wide",
)

apply_saas_theme()
render_sidebar_brand()

st.title("📈 Historical Customer & Churn Analytics")
st.caption(
    "Explore observed customer churn patterns, demographic segments, and revenue exposure "
    "from historical billing data (distinct from model predictions)."
)


@st.cache_data
def load_analytics_dataset() -> tuple[pd.DataFrame, str]:
    """Load authentic Telco dataset from raw CSV or cleaned processed CSV fallback."""
    try:
        raw_path = resolve_dataset_path(raw_dir=RAW_DATA_DIR)
        raw_df = pd.read_csv(raw_path)
        source_label = f"Raw dataset ({raw_path.name})"
    except DatasetNotFoundError:
        cleaned_path = PROCESSED_DATA_DIR / CLEANED_DATASET_FILENAME
        if not cleaned_path.is_file():
            raise FileNotFoundError(
                "Dataset not found in `data/raw/` or `data/processed/`. "
                "Place `WA_Fn-UseC_-Telco-Customer-Churn.csv` inside `data/raw/`."
            )
        raw_df = pd.read_csv(cleaned_path)
        source_label = f"Processed dataset ({cleaned_path.name})"

    df = clean_data(raw_df, drop_duplicates=False)
    df["ChurnBinary"] = df["Churn"].map({"Yes": 1, "No": 0}).astype(int)
    df["SeniorStatus"] = df["SeniorCitizen"].map({0: "Non-Senior", 1: "Senior"})
    df["TenureGroup"] = pd.cut(
        df["tenure"],
        bins=[-1, 12, 24, 48, float("inf")],
        labels=["0-12m", "13-24m", "25-48m", "49+m"],
    ).astype(str)
    return df, source_label


try:
    df, dataset_source = load_analytics_dataset()
except Exception as exc:
    st.error(str(exc))
    st.stop()

# -------------------- Sidebar Filters --------------------
st.sidebar.header("Dashboard Filters")

contract_opts = sorted(df["Contract"].dropna().unique())
selected_contracts = st.sidebar.multiselect(
    "Contract Type", options=contract_opts, default=contract_opts
)

internet_opts = sorted(df["InternetService"].dropna().unique())
selected_internet = st.sidebar.multiselect(
    "Internet Service", options=internet_opts, default=internet_opts
)

payment_opts = sorted(df["PaymentMethod"].dropna().unique())
selected_payments = st.sidebar.multiselect(
    "Payment Method", options=payment_opts, default=payment_opts
)

tenure_opts = ["0-12m", "13-24m", "25-48m", "49+m"]
selected_tenure = st.sidebar.multiselect(
    "Tenure Group", options=tenure_opts, default=tenure_opts
)

senior_opts = ["Non-Senior", "Senior"]
selected_senior = st.sidebar.multiselect(
    "Senior Citizen Status", options=senior_opts, default=senior_opts
)

filtered = df[
    df["Contract"].isin(selected_contracts)
    & df["InternetService"].isin(selected_internet)
    & df["PaymentMethod"].isin(selected_payments)
    & df["TenureGroup"].isin(selected_tenure)
    & df["SeniorStatus"].isin(selected_senior)
].copy()

if filtered.empty:
    st.warning("No customer records match the selected sidebar filters.")
    st.stop()

# -------------------- Customer Overview KPIs --------------------
total_customers = int(len(filtered))
churned_customers = int(filtered["ChurnBinary"].sum())
retained_customers = total_customers - churned_customers
churn_rate = churned_customers / total_customers if total_customers else 0.0
retention_rate = 1.0 - churn_rate

st.subheader("1. Customer Overview (Historical Observed Outcomes)")
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Total Customers", f"{total_customers:,}")
k2.metric("Churned Customers", f"{churned_customers:,}")
k3.metric("Retained Customers", f"{retained_customers:,}")
k4.metric("Observed Churn Rate", f"{churn_rate:.2%}")
k5.metric("Retention Rate", f"{retention_rate:.2%}")

st.caption(
    f"Source: {dataset_source} | Filtered view reflects **historical observed churn**, "
    "not future model predictions."
)

# -------------------- Dynamic Business Insights --------------------
st.divider()
st.subheader("2. Automated Business Insights (Computed from Active Filter)")


def _highest_churn_segment(frame: pd.DataFrame, col: str) -> tuple[str, float, int]:
    grouped = (
        frame.groupby(col, observed=False)["ChurnBinary"]
        .agg(count="count", rate="mean")
        .sort_values("rate", ascending=False)
    )
    top_idx = str(grouped.index[0])
    return top_idx, float(grouped.iloc[0]["rate"]), int(grouped.iloc[0]["count"])


top_contract, top_contract_rate, top_contract_n = _highest_churn_segment(filtered, "Contract")
top_payment, top_payment_rate, top_payment_n = _highest_churn_segment(filtered, "PaymentMethod")
top_tenure, top_tenure_rate, top_tenure_n = _highest_churn_segment(filtered, "TenureGroup")

churned_only = filtered[filtered["ChurnBinary"] == 1]
monthly_rev_exposed = float(churned_only["MonthlyCharges"].sum())
total_monthly_rev = float(filtered["MonthlyCharges"].sum())
rev_share_exposed = monthly_rev_exposed / total_monthly_rev if total_monthly_rev > 0 else 0.0

seg_exposure = (
    churned_only.groupby(["Contract", "InternetService"], observed=False)["MonthlyCharges"]
    .agg(churned_customers="count", monthly_exposure="sum")
    .reset_index()
    .sort_values("monthly_exposure", ascending=False)
)

i1, i2 = st.columns(2)
with i1:
    st.markdown(
        f"""
        - **Highest-Churn Contract:** `{top_contract}` exhibits **{top_contract_rate:.1%}** churn (`n = {top_contract_n:,}`).
        - **Highest-Churn Payment Method:** `{top_payment}` exhibits **{top_payment_rate:.1%}** churn (`n = {top_payment_n:,}`).
        - **Highest-Churn Tenure Group:** `{top_tenure}` exhibits **{top_tenure_rate:.1%}** churn (`n = {top_tenure_n:,}`).
        """
    )
with i2:
    if not seg_exposure.empty:
        top_seg = seg_exposure.iloc[0]
        st.markdown(
            f"""
            - **Monthly Revenue at Risk (Churned):** **${monthly_rev_exposed:,.2f}/mo** ({rev_share_exposed:.1%} of filtered recurring revenue).
            - **Largest Revenue Exposure Segment:** `{top_seg['Contract']} × {top_seg['InternetService']}` accounts for **${top_seg['monthly_exposure']:,.2f}/mo** across **{int(top_seg['churned_customers']):,}** churned customers.
            """
        )
    else:
        st.info("No churned customers exist within the current filter selection.")

# -------------------- Churn & Core Segmentation --------------------
st.divider()
st.subheader("3. Customer Churn & Service Segmentation")

col_a, col_b = st.columns(2)
with col_a:
    render_churn_distribution(filtered, target_column="Churn")
with col_b:
    render_customer_segmentation(filtered, "Contract", title="Observed Churn Rate by Contract Type")

col_c, col_d = st.columns(2)
with col_c:
    render_customer_segmentation(filtered, "PaymentMethod", title="Observed Churn Rate by Payment Method")
with col_d:
    render_customer_segmentation(filtered, "InternetService", title="Observed Churn Rate by Internet Service")

# -------------------- Lifecycle & Demographics --------------------
st.divider()
st.subheader("4. Tenure Lifecycle & Demographic Segmentation")

render_customer_segmentation(filtered, "TenureGroup", title="Observed Churn Rate by Tenure Group")

d1, d2, d3 = st.columns(3)
with d1:
    render_customer_segmentation(filtered, "SeniorStatus", title="Churn Rate by Senior Status")
with d2:
    render_customer_segmentation(filtered, "gender", title="Churn Rate by Gender")
with d3:
    render_customer_segmentation(filtered, "Dependents", title="Churn Rate by Dependents")

# -------------------- Financial Analysis --------------------
st.divider()
st.subheader("5. Financial & Revenue Exposure Analysis")

avg_mc_all = float(filtered["MonthlyCharges"].mean())
avg_mc_churn = float(churned_only["MonthlyCharges"].mean()) if not churned_only.empty else 0.0
cum_rev_churn = float(churned_only["TotalCharges"].sum()) if not churned_only.empty else 0.0

f1, f2, f3, f4 = st.columns(4)
f1.metric("Avg Monthly Charge (All)", f"${avg_mc_all:,.2f}")
f2.metric("Avg Monthly Charge (Churned)", f"${avg_mc_churn:,.2f}")
f3.metric("Monthly Revenue Exposed", f"${monthly_rev_exposed:,.2f}")
f4.metric("Cumulative Churned Spend", f"${cum_rev_churn:,.0f}")

fin_left, fin_right = st.columns(2)
with fin_left:
    fig_mc = px.box(
        filtered,
        x="Churn",
        y="MonthlyCharges",
        color="Churn",
        color_discrete_map=CHURN_COLOR_MAP,
        title="Monthly Charges Distribution by Observed Churn",
        labels={"MonthlyCharges": "Monthly Charges ($)", "Churn": "Observed Churn"},
    )
    fig_mc.update_layout(template="plotly_white", showlegend=False)
    st.plotly_chart(fig_mc, use_container_width=True)

with fin_right:
    fig_tc = px.box(
        filtered,
        x="Churn",
        y="TotalCharges",
        color="Churn",
        color_discrete_map=CHURN_COLOR_MAP,
        title="Cumulative Total Charges by Observed Churn",
        labels={"TotalCharges": "Total Charges ($)", "Churn": "Observed Churn"},
    )
    fig_tc.update_layout(template="plotly_white", showlegend=False)
    st.plotly_chart(fig_tc, use_container_width=True)

seg_charges = (
    filtered.groupby(["Contract", "InternetService"], observed=False)["MonthlyCharges"]
    .agg(avg_monthly_charges="mean", customers="count")
    .reset_index()
)
seg_charges["avg_monthly_charges"] = seg_charges["avg_monthly_charges"].round(2)

fig_seg_rev = px.bar(
    seg_charges,
    x="Contract",
    y="avg_monthly_charges",
    color="InternetService",
    barmode="group",
    text_auto=".2f",
    hover_data=["customers"],
    title="Average Monthly Charges ($) by Contract & Internet Service Segment",
    labels={"avg_monthly_charges": "Avg Monthly Charges ($)"},
)
fig_seg_rev.update_layout(template="plotly_white")
st.plotly_chart(fig_seg_rev, use_container_width=True)

# -------------------- Data Explorer --------------------
with st.expander("Inspect Filtered Customer Records"):
    st.dataframe(
        filtered.drop(columns=["ChurnBinary", "SeniorStatus", "TenureGroup"]),
        use_container_width=True,
        hide_index=True,
    )
