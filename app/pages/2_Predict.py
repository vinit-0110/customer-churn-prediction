"""Individual customer churn prediction page with validation and local SHAP insights."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.components.metrics import (
    apply_saas_theme,
    load_json_artifact,
    render_sidebar_brand,
)
from src.config import MODEL_METADATA_PATH, MODEL_PATH, RISK_THRESHOLDS
from src.explainability import explain_single_customer
from src.predict import (
    generate_retention_recommendations,
    load_prediction_artifacts,
    predict_single_customer,
    validate_customer_consistency,
)

st.set_page_config(
    page_title="Customer Prediction | ChurnIQ",
    page_icon="🎯",
    layout="wide",
)

apply_saas_theme()
render_sidebar_brand()

st.title("🎯 Individual Customer Prediction")
st.caption(
    "Configure a customer profile to estimate churn probability, inspect real-time SHAP "
    "feature contributions, and review tailored retention recommendations."
)

if not MODEL_PATH.exists() or not MODEL_METADATA_PATH.exists():
    st.error(
        "Trained model artifacts are missing. "
        "Run `python -m src.train` and `python -m src.evaluate` first."
    )
    st.stop()


@st.cache_resource
def _get_cached_model():
    return load_prediction_artifacts()


model, metadata = _get_cached_model()
threshold = float(metadata.get("classification_threshold", 0.50))

st.subheader("Customer Profile & Subscription Details")

# Section 1: Demographics & Tenure
with st.container(border=True):
    st.markdown("#### 1. Customer Profile")
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        gender = st.selectbox("Gender", ["Female", "Male"])
    with c2:
        senior_citizen = st.selectbox(
            "Senior Citizen",
            [0, 1],
            format_func=lambda v: "Yes" if v == 1 else "No",
        )
    with c3:
        partner = st.selectbox("Has Partner", ["No", "Yes"])
    with c4:
        dependents = st.selectbox("Has Dependents", ["No", "Yes"])
    with c5:
        tenure = st.number_input(
            "Tenure (months)",
            min_value=0,
            max_value=120,
            value=6,
            step=1,
            help="Months the customer has stayed with the company (0 = brand-new signup).",
        )

# Section 2: Phone & Contract Subscription (reactive logical rules)
with st.container(border=True):
    st.markdown("#### 2. Subscription & Contract")
    c1, c2, c3 = st.columns(3)
    with c1:
        phone_service = st.selectbox("Phone Service", ["Yes", "No"])
        if phone_service == "No":
            multiple_lines = st.selectbox(
                "Multiple Lines",
                ["No phone service"],
                disabled=True,
                help="Automatically set to 'No phone service' when Phone Service is No.",
            )
        else:
            multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes"])

    with c2:
        internet_service = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
        contract = st.selectbox(
            "Contract Type",
            ["Month-to-month", "One year", "Two year"],
        )

    with c3:
        paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )

# Section 3: Internet Add-on Services (reactively gated by InternetService)
with st.container(border=True):
    st.markdown("#### 3. Internet Add-on Services")
    c1, c2, c3 = st.columns(3)
    if internet_service == "No":
        st.caption(
            "Internet Service is set to **No** — all internet add-ons are automatically "
            "locked to `No internet service` for schema consistency."
        )
        online_security = c1.selectbox("Online Security", ["No internet service"], disabled=True)
        online_backup = c1.selectbox("Online Backup", ["No internet service"], disabled=True)
        device_protection = c2.selectbox("Device Protection", ["No internet service"], disabled=True)
        tech_support = c2.selectbox("Tech Support", ["No internet service"], disabled=True)
        streaming_tv = c3.selectbox("Streaming TV", ["No internet service"], disabled=True)
        streaming_movies = c3.selectbox("Streaming Movies", ["No internet service"], disabled=True)
    else:
        addon_choices = ["No", "Yes"]
        online_security = c1.selectbox("Online Security", addon_choices)
        online_backup = c1.selectbox("Online Backup", addon_choices)
        device_protection = c2.selectbox("Device Protection", addon_choices)
        tech_support = c2.selectbox("Tech Support", addon_choices)
        streaming_tv = c3.selectbox("Streaming TV", addon_choices)
        streaming_movies = c3.selectbox("Streaming Movies", addon_choices)

# Section 4: Billing Information
with st.container(border=True):
    st.markdown("#### 4. Billing & Charges")
    c1, c2 = st.columns(2)
    with c1:
        monthly_charges = st.number_input(
            "Monthly Charges ($)",
            min_value=1.0,
            max_value=1000.0,
            value=85.0,
            step=1.0,
            format="%.2f",
        )
    with c2:
        if tenure == 0:
            total_charges = st.number_input(
                "Total Charges ($)",
                min_value=0.0,
                max_value=0.0,
                value=0.0,
                disabled=True,
                format="%.2f",
                help="New customers with 0 months of tenure have $0.00 cumulative charges.",
            )
        else:
            default_total = round(float(tenure) * float(monthly_charges), 2)
            total_charges = st.number_input(
                "Total Charges ($)",
                min_value=0.01,
                max_value=100000.0,
                value=default_total,
                step=10.0,
                format="%.2f",
                help="Cumulative amount billed to the customer to date.",
            )

customer = {
    "gender": gender,
    "SeniorCitizen": int(senior_citizen),
    "Partner": partner,
    "Dependents": dependents,
    "tenure": int(tenure),
    "PhoneService": phone_service,
    "MultipleLines": multiple_lines,
    "InternetService": internet_service,
    "OnlineSecurity": online_security,
    "OnlineBackup": online_backup,
    "DeviceProtection": device_protection,
    "TechSupport": tech_support,
    "StreamingTV": streaming_tv,
    "StreamingMovies": streaming_movies,
    "Contract": contract,
    "PaperlessBilling": paperless_billing,
    "PaymentMethod": payment_method,
    "MonthlyCharges": float(monthly_charges),
    "TotalCharges": float(total_charges),
}

validation_errors = validate_customer_consistency(customer)
if validation_errors:
    for err in validation_errors:
        st.warning(err)

predict_clicked = st.button(
    "Predict Churn Risk",
    type="primary",
    use_container_width=True,
    disabled=bool(validation_errors),
)

if predict_clicked:
    try:
        with st.spinner("Computing churn prediction and SHAP feature attributions..."):
            result = predict_single_customer(customer, model=model, metadata=metadata)
            shap_result = explain_single_customer(
                model=model,
                customer_df=pd.DataFrame([customer]),
                top_n=10,
            )

        probability = float(result["churn_probability"])
        predicted_label = str(result["predicted_label"])
        risk = str(result["risk_level"])
        decision_threshold = float(result["decision_threshold"])

        st.divider()
        st.subheader("Prediction Result")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Churn Probability", f"{probability:.1%}")
        m2.metric(
            "Predicted Classification",
            "Likely to Churn (Yes)" if predicted_label == "Yes" else "Likely to Stay (No)",
        )
        m3.metric("Risk Category", risk)
        m4.metric("Classification Threshold", f"{decision_threshold:.3f}")

        st.progress(
            min(max(probability, 0.0), 1.0),
            text=(
                f"Estimated Churn Probability: {probability:.1%} "
                f"(Decision Cutoff: {decision_threshold:.1%})"
            ),
        )

        st.info(
            f"**How to interpret this result:** The model estimates a **{probability:.1%}** probability "
            f"that this customer profile matches historical churners. Because "
            f"`{probability:.3f}` {'≥' if probability >= decision_threshold else '<'} "
            f"the tuned classification threshold `{decision_threshold:.3f}`, the customer is classified as "
            f"**{predicted_label}**. Risk tier (**{risk}**) is assigned using documented probability cutoffs "
            f"(Low < {RISK_THRESHOLDS['low_max']:.0%}, Medium {RISK_THRESHOLDS['low_max']:.0%}–"
            f"{RISK_THRESHOLDS['medium_max']:.0%}, High ≥ {RISK_THRESHOLDS['medium_max']:.0%}). "
            "Predictions are statistical estimates, not guarantees of future behavior."
        )

        st.subheader("Key Contributing Factors (SHAP Local Explanation)")
        if shap_result.get("available"):
            contrib_df = shap_result["contributions"].copy()
            st.caption(
                f"Explainer: `{shap_result['explainer_used']}`. Positive values push predicted churn risk "
                "higher; negative values push risk lower. Contributions reflect model associations, not causation."
            )

            plot_df = contrib_df.sort_values("shap_contribution", ascending=True)
            fig = px.bar(
                plot_df,
                x="shap_contribution",
                y="feature_name",
                color="impact_direction",
                color_discrete_map={
                    "Increases churn risk": "#DC2626",
                    "Decreases churn risk": "#2563EB",
                },
                orientation="h",
                hover_data={"feature_value": True, "shap_contribution": ":.4f"},
                title="Top Feature Contributions for This Customer",
            )
            fig.update_layout(
                template="plotly_white",
                xaxis_title="SHAP Contribution (Impact on Model Output)",
                yaxis_title="",
                legend_title="Direction",
                margin={"t": 50, "l": 10, "r": 10, "b": 10},
            )
            st.plotly_chart(fig, use_container_width=True)

            col_inc, col_dec = st.columns(2)
            with col_inc:
                st.markdown("**Factors Increasing Predicted Risk**")
                inc_items = shap_result.get("top_increasing", [])
                if inc_items:
                    for item in inc_items:
                        st.write(
                            f"- `{item['feature_name']}` = **{item['feature_value']}** "
                            f"(`+{item['shap_contribution']:.4f}`)"
                        )
                else:
                    st.write("No strong risk-increasing factors identified.")

            with col_dec:
                st.markdown("**Factors Decreasing Predicted Risk**")
                dec_items = shap_result.get("top_decreasing", [])
                if dec_items:
                    for item in dec_items:
                        st.write(
                            f"- `{item['feature_name']}` = **{item['feature_value']}** "
                            f"(`{item['shap_contribution']:.4f}`)"
                        )
                else:
                    st.write("No strong protective factors identified.")
        else:
            st.warning(
                shap_result.get(
                    "reason",
                    "SHAP explanation is currently unavailable for this prediction.",
                )
            )

        st.subheader("Tailored Retention Recommendations")
        recommendations = generate_retention_recommendations(customer, risk)
        if risk == "High":
            st.error("High churn risk profile — proactive retention outreach recommended.")
        elif risk == "Medium":
            st.warning("Medium churn risk profile — targeted monitoring recommended.")
        else:
            st.success("Low churn risk profile — standard retention engagement recommended.")

        for rec in recommendations:
            st.markdown(f"- {rec}")

        st.caption(
            "Disclaimer: Machine learning predictions and SHAP explanations estimate statistical risk "
            "patterns from historical data and do not guarantee future customer outcomes or establish causation."
        )

    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
