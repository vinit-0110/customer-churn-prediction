"""Shared SaaS UI theme, artifact loaders, and KPI components for ChurnIQ."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, MutableMapping

import pandas as pd
import streamlit as st

from src.config import MODEL_METADATA_PATH, MODEL_PATH

RISK_COLOR_MAP: dict[str, str] = {
    "Low": "#16A34A",
    "Medium": "#D97706",
    "High": "#DC2626",
}

CHURN_COLOR_MAP: dict[str, str] = {
    "No": "#2563EB",
    "Yes": "#DC2626",
    "Retained": "#2563EB",
    "Churned": "#DC2626",
}


def apply_saas_theme() -> None:
    """Inject consistent blue-and-white SaaS dashboard styling across pages."""
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #F8FAFC;
            color: #0F172A;
        }
        .block-container {
            padding-top: 1.75rem;
            padding-bottom: 2.5rem;
            max-width: 1320px;
        }
        .churniq-hero {
            padding: 1.75rem 2rem;
            border-radius: 14px;
            background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 60%, #2563EB 100%);
            color: #FFFFFF;
            margin-bottom: 1.5rem;
            border: 1px solid #1E40AF;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.08);
        }
        .churniq-hero h1 {
            color: #FFFFFF;
            margin: 0 0 0.45rem 0;
            font-size: 2rem;
            font-weight: 700;
            letter-spacing: -0.02em;
        }
        .churniq-hero p {
            color: #DBEAFE;
            margin: 0;
            font-size: 1.02rem;
            line-height: 1.5;
        }
        .churniq-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1.2rem 1.25rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
            height: 100%;
        }
        .churniq-card h4 {
            margin: 0 0 0.35rem 0;
            color: #0F172A;
            font-size: 1.02rem;
            font-weight: 600;
        }
        .churniq-card p {
            margin: 0;
            color: #475569;
            font-size: 0.9rem;
            line-height: 1.45;
        }
        div[data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 0.95rem 1.1rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }
        div[data-testid="stMetricLabel"] {
            color: #475569;
            font-weight: 600;
        }
        div[data-testid="stMetricValue"] {
            color: #0F172A;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_brand() -> None:
    """Render consistent sidebar branding and model status indicator."""
    with st.sidebar:
        st.markdown("### 📊 ChurnIQ")
        st.caption("Customer Churn Intelligence")
        st.divider()
        if MODEL_PATH.exists() and MODEL_METADATA_PATH.exists():
            meta = load_json_artifact(MODEL_METADATA_PATH)
            model_name = meta.get("selected_model_name", "Trained Model")
            threshold = meta.get("classification_threshold", 0.50)
            st.success(f"Model Ready: {model_name}")
            st.caption(f"Decision Threshold: `{float(threshold):.3f}`")
        else:
            st.warning("Model artifacts not found")
        st.divider()


def load_json_artifact(path: str | Path) -> dict[str, Any]:
    """Load a JSON report safely, bypassing stale cache when file mtime changes."""
    file_path = Path(path)
    if not file_path.is_file():
        return {}
    mtime = file_path.stat().st_mtime
    return _cached_read_json(str(file_path), mtime)


@st.cache_data
def _cached_read_json(path_str: str, mtime: float) -> dict[str, Any]:
    try:
        return json.loads(Path(path_str).read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def load_csv_artifact(path: str | Path) -> pd.DataFrame:
    """Load a CSV report safely, invalidating cache when file mtime changes."""
    file_path = Path(path)
    if not file_path.is_file():
        return pd.DataFrame()
    mtime = file_path.stat().st_mtime
    return _cached_read_csv(str(file_path), mtime)


@st.cache_data
def _cached_read_csv(path_str: str, mtime: float) -> pd.DataFrame:
    try:
        return pd.read_csv(path_str)
    except Exception:
        return pd.DataFrame()


def compute_upload_signature(filename: str, content_bytes: bytes) -> str:
    """Return a deterministic content signature for an uploaded batch file."""
    digest = hashlib.sha256(content_bytes).hexdigest()
    return f"{filename}:{len(content_bytes)}:{digest}"


def reconcile_batch_session_state(
    session_state: MutableMapping[str, Any],
    current_signature: str | None,
) -> bool:
    """Clear cached batch prediction results whenever upload state changes.

    Returns True if existing cached predictions were invalidated.
    """
    previous_signature = session_state.get("batch_file_signature")
    if current_signature is None:
        had_state = "batch_predictions" in session_state or previous_signature is not None
        session_state.pop("batch_predictions", None)
        session_state.pop("batch_file_signature", None)
        session_state.pop("batch_validation_summary", None)
        return had_state

    if previous_signature != current_signature:
        session_state.pop("batch_predictions", None)
        session_state.pop("batch_validation_summary", None)
        session_state["batch_file_signature"] = current_signature
        return True

    return False


def render_metric_card(
    label: str,
    value: str | int | float,
    delta: str | None = None,
    help_text: str | None = None,
) -> None:
    """Render a single Streamlit metric card."""
    st.metric(
        label=label,
        value=value,
        delta=delta,
        help=help_text,
    )


def render_metric_row(metrics: list[dict[str, Any]]) -> None:
    """Render multiple metrics in a responsive Streamlit column layout."""
    if not metrics:
        st.info("No metrics are available.")
        return

    columns = st.columns(len(metrics))
    for column, metric in zip(columns, metrics):
        with column:
            render_metric_card(
                label=str(metric.get("label", "Metric")),
                value=metric.get("value", "N/A"),
                delta=metric.get("delta"),
                help_text=metric.get("help"),
            )


def format_percentage(value: float | int | None, decimals: int = 1) -> str:
    """Format a decimal ratio as a percentage."""
    if value is None:
        return "N/A"
    return f"{float(value) * 100:.{decimals}f}%"


def format_number(value: float | int | None, decimals: int = 2) -> str:
    """Format a numeric value for dashboard display."""
    if value is None:
        return "N/A"
    return f"{float(value):,.{decimals}f}"
