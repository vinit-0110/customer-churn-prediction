"""Reusable Plotly charts for the ChurnIQ Streamlit dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.components.metrics import CHURN_COLOR_MAP, RISK_COLOR_MAP


def render_churn_distribution(
    data: pd.DataFrame,
    target_column: str = "Churn",
) -> None:
    """Display the distribution of churned and retained customers."""
    if target_column not in data.columns:
        st.warning(f"Column '{target_column}' is missing.")
        return

    counts = (
        data[target_column]
        .astype(str)
        .value_counts()
        .rename_axis("Churn")
        .reset_index(name="Customers")
    )

    fig = px.pie(
        counts,
        names="Churn",
        values="Customers",
        color="Churn",
        color_discrete_map=CHURN_COLOR_MAP,
        hole=0.52,
        title="Observed Customer Churn Distribution",
    )
    fig.update_layout(
        legend_title="Customer Status",
        template="plotly_white",
        margin={"t": 50, "l": 10, "r": 10, "b": 10},
    )
    st.plotly_chart(fig, use_container_width=True)


def render_risk_distribution(predictions: pd.DataFrame) -> None:
    """Display the distribution of predicted customer risk levels."""
    if "risk_level" not in predictions.columns:
        st.warning("Risk level information is unavailable.")
        return

    order = ["Low", "Medium", "High"]
    counts = (
        predictions["risk_level"]
        .value_counts()
        .reindex(order, fill_value=0)
        .rename_axis("Risk Level")
        .reset_index(name="Customers")
    )

    fig = px.bar(
        counts,
        x="Risk Level",
        y="Customers",
        color="Risk Level",
        color_discrete_map=RISK_COLOR_MAP,
        title="Predicted Customer Risk Distribution",
        text="Customers",
        category_orders={"Risk Level": order},
    )
    fig.update_traces(textposition="outside", showlegend=False)
    fig.update_layout(
        template="plotly_white",
        yaxis_range=[0, max(int(counts["Customers"].max()) * 1.18, 1)],
        margin={"t": 50, "l": 10, "r": 10, "b": 10},
    )
    st.plotly_chart(fig, use_container_width=True)


def render_model_comparison(
    comparison: pd.DataFrame,
    metric: str = "val_roc_auc",
    title: str | None = None,
) -> None:
    """Compare model performance using a selected metric column."""
    if comparison.empty:
        st.info("No model comparison results are available.")
        return

    model_column = next(
        (
            column
            for column in ("model_name", "model", "name", "model_key")
            if column in comparison.columns
        ),
        None,
    )

    if model_column is None or metric not in comparison.columns:
        st.warning("The model comparison data has an unexpected format.")
        return

    plot_df = comparison.sort_values(metric, ascending=True)
    fig = px.bar(
        plot_df,
        x=metric,
        y=model_column,
        orientation="h",
        title=title or f"Model Comparison — {metric.replace('_', ' ').upper()}",
        text_auto=".4f",
        color_discrete_sequence=["#2563EB"],
    )
    fig.update_layout(
        xaxis_range=[0, 1.05],
        yaxis_title="",
        xaxis_title=metric.replace("_", " ").upper(),
        template="plotly_white",
        margin={"t": 50, "l": 10, "r": 10, "b": 10},
    )
    st.plotly_chart(fig, use_container_width=True)


def render_feature_importance(
    importance: pd.DataFrame,
    feature_column: str = "feature",
    importance_column: str = "mean_absolute_shap",
    top_n: int = 15,
) -> None:
    """Display the most influential features ranked by mean absolute SHAP."""
    required = {feature_column, importance_column}
    if not required.issubset(importance.columns):
        st.warning("Feature importance data is incomplete.")
        return

    top_features = (
        importance.nlargest(top_n, importance_column)
        .sort_values(importance_column, ascending=True)
    )

    fig = px.bar(
        top_features,
        x=importance_column,
        y=feature_column,
        orientation="h",
        title=f"Top {top_n} Global Churn Drivers (Mean |SHAP|)",
        color_discrete_sequence=["#2563EB"],
    )
    fig.update_layout(
        template="plotly_white",
        yaxis_title="",
        xaxis_title="Mean |SHAP| Value",
        margin={"t": 50, "l": 10, "r": 10, "b": 10},
    )
    st.plotly_chart(fig, use_container_width=True)


def render_customer_segmentation(
    data: pd.DataFrame,
    segment_column: str,
    target_column: str = "Churn",
    title: str | None = None,
) -> None:
    """Display observed churn rate across customer segments."""
    required = {segment_column, target_column}
    if not required.issubset(data.columns):
        st.warning("Required segmentation columns are missing.")
        return

    frame = data.copy()
    if not pd.api.types.is_numeric_dtype(frame[target_column]):
        frame[target_column] = frame[target_column].map(
            {"Yes": 1, "No": 0, 1: 1, 0: 0}
        )

    summary = (
        frame.groupby(segment_column, observed=False, dropna=False)
        .agg(
            customers=(target_column, "size"),
            churned=(target_column, "sum"),
            churn_rate=(target_column, "mean"),
        )
        .reset_index()
    )
    summary["churn_rate_percent"] = (summary["churn_rate"] * 100.0).round(2)

    fig = px.bar(
        summary,
        x=segment_column,
        y="churn_rate_percent",
        title=title or f"Observed Churn Rate by {segment_column}",
        text="churn_rate_percent",
        hover_data={"customers": True, "churned": True, "churn_rate_percent": ":.2f"},
        color="churn_rate_percent",
        color_continuous_scale=["#60A5FA", "#2563EB", "#DC2626"],
    )
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig.update_layout(
        yaxis_title="Observed Churn Rate (%)",
        yaxis_range=[0, max(float(summary["churn_rate_percent"].max()) * 1.18, 10)],
        coloraxis_showscale=False,
        template="plotly_white",
        margin={"t": 50, "l": 10, "r": 10, "b": 10},
    )
    st.plotly_chart(fig, use_container_width=True)


def render_roc_curve(
    false_positive_rate: list[float],
    true_positive_rate: list[float],
    auc: float,
) -> None:
    """Display a model ROC curve."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=false_positive_rate,
            y=true_positive_rate,
            mode="lines",
            name=f"ROC-AUC: {auc:.3f}",
            line={"color": "#2563EB", "width": 2.5},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            line={"dash": "dash", "color": "#94A3B8"},
            name="Random Classifier",
        )
    )
    fig.update_layout(
        title="Receiver Operating Characteristic",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        template="plotly_white",
    )
    st.plotly_chart(fig, use_container_width=True)
