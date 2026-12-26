"""Exploratory Data Analysis computations and visualizations for Telco Customer Churn."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns

from src.config import FIGURES_DIR, PROCESSED_DATA_DIR
from src.data_loader import load_raw_dataset
from src.preprocessing import CLEANED_DATASET_FILENAME, clean_data

# Use non-interactive backend safely when generating figures outside Jupyter.
if "ipykernel" not in matplotlib.sys.modules if hasattr(matplotlib, "sys") else True:
    import sys

    if "ipykernel" not in sys.modules:
        matplotlib.use("Agg")

RETAINED_COLOR = "#2563EB"
CHURNED_COLOR = "#DC2626"
NEUTRAL_COLOR = "#475569"
CHURN_PALETTE = {"No": RETAINED_COLOR, "Yes": CHURNED_COLOR}

TENURE_BINS = [-1, 12, 24, 48, 72]
TENURE_LABELS = ["0-12m", "13-24m", "25-48m", "49-72m"]

MONTHLY_CHARGE_BINS = [0, 35, 70, 95, 150]
MONTHLY_CHARGE_LABELS = ["Low (<$35)", "Moderate ($35-$70)", "High ($70-$95)", "Premium (>$95)"]

ANALYSIS_CATEGORICAL_COLS = (
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "Contract",
    "PaymentMethod",
    "InternetService",
    "OnlineSecurity",
    "TechSupport",
    "PaperlessBilling",
)


@dataclass
class EDAResults:
    """Structured container of EDA metrics and generated visualization paths."""

    total_customers: int
    churned_customers: int
    retained_customers: int
    churn_rate: float
    retention_rate: float
    numeric_summary: pd.DataFrame
    correlation_matrix: pd.DataFrame
    categorical_breakdowns: dict[str, pd.DataFrame]
    tenure_band_breakdown: pd.DataFrame
    charge_tier_breakdown: pd.DataFrame
    contract_internet_matrix: pd.DataFrame
    saved_figures: list[Path]


def prepare_eda_dataframe(df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Load cleaned Telco dataset and append derived EDA helper columns."""
    if df is None:
        cleaned_path = PROCESSED_DATA_DIR / CLEANED_DATASET_FILENAME
        if cleaned_path.is_file():
            eda_df = pd.read_csv(cleaned_path)
        else:
            eda_df = clean_data(load_raw_dataset())
    else:
        eda_df = clean_data(df)

    eda_df = eda_df.copy()
    eda_df["ChurnFlag"] = (eda_df["Churn"] == "Yes").astype(int)
    eda_df["SeniorStatus"] = eda_df["SeniorCitizen"].map({0: "Non-Senior", 1: "Senior"})
    eda_df["TenureBand"] = pd.cut(
        eda_df["tenure"],
        bins=TENURE_BINS,
        labels=TENURE_LABELS,
    )
    eda_df["MonthlyChargeTier"] = pd.cut(
        eda_df["MonthlyCharges"],
        bins=MONTHLY_CHARGE_BINS,
        labels=MONTHLY_CHARGE_LABELS,
    )
    return eda_df


def compute_categorical_churn_table(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Compute customer counts, churned counts, and churn rate for a grouping column."""
    grouped = (
        df.groupby(column, observed=False)["ChurnFlag"]
        .agg(customers="count", churned="sum", churn_rate="mean")
        .reset_index()
    )
    grouped["retained"] = grouped["customers"] - grouped["churned"]
    grouped["churn_rate_pct"] = (grouped["churn_rate"] * 100.0).round(2)
    grouped["share_of_total_pct"] = (grouped["customers"] / len(df) * 100.0).round(2)
    return grouped


def compute_eda_summary(df: pd.DataFrame) -> EDAResults:
    """Compute core EDA aggregations across numerical, categorical, and segmented cuts."""
    eda_df = df if "ChurnFlag" in df.columns else prepare_eda_dataframe(df)

    total_customers = int(len(eda_df))
    churned_customers = int(eda_df["ChurnFlag"].sum())
    retained_customers = total_customers - churned_customers
    churn_rate = churned_customers / total_customers if total_customers else 0.0
    retention_rate = 1.0 - churn_rate

    numeric_summary = (
        eda_df.groupby("Churn")[["tenure", "MonthlyCharges", "TotalCharges"]]
        .agg(["count", "mean", "median", "std", "min", "max"])
        .round(2)
    )

    corr_cols = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges", "ChurnFlag"]
    correlation_matrix = eda_df[corr_cols].corr().round(4)

    categorical_breakdowns = {
        col: compute_categorical_churn_table(eda_df, col)
        for col in ANALYSIS_CATEGORICAL_COLS
        if col in eda_df.columns
    }

    tenure_band_breakdown = compute_categorical_churn_table(eda_df, "TenureBand")
    charge_tier_breakdown = compute_categorical_churn_table(eda_df, "MonthlyChargeTier")

    contract_internet_matrix = (
        eda_df.groupby(["Contract", "InternetService"], observed=False)["ChurnFlag"]
        .agg(customers="count", churned="sum", churn_rate="mean")
        .reset_index()
    )
    contract_internet_matrix["churn_rate_pct"] = (
        contract_internet_matrix["churn_rate"] * 100.0
    ).round(2)

    return EDAResults(
        total_customers=total_customers,
        churned_customers=churned_customers,
        retained_customers=retained_customers,
        churn_rate=churn_rate,
        retention_rate=retention_rate,
        numeric_summary=numeric_summary,
        correlation_matrix=correlation_matrix,
        categorical_breakdowns=categorical_breakdowns,
        tenure_band_breakdown=tenure_band_breakdown,
        charge_tier_breakdown=charge_tier_breakdown,
        contract_internet_matrix=contract_internet_matrix,
        saved_figures=[],
    )


def _apply_clean_style() -> None:
    """Configure readable publication style for Matplotlib/Seaborn figures."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _save_and_close(fig: plt.Figure, path: Path) -> Path:
    """Save Matplotlib figure cleanly and release memory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_churn_distribution(df: pd.DataFrame, output_dir: Path) -> Path:
    """Plot overall customer churn counts and percentage share."""
    _apply_clean_style()
    counts = df["Churn"].value_counts().reindex(["No", "Yes"])
    total = int(counts.sum())

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    bars = axes[0].bar(
        ["Retained (No)", "Churned (Yes)"],
        counts.values,
        color=[RETAINED_COLOR, CHURNED_COLOR],
        width=0.55,
    )
    axes[0].set_title("Customer Churn Count Distribution")
    axes[0].set_xlabel("Churn Status")
    axes[0].set_ylabel("Number of Customers")
    axes[0].set_ylim(0, counts.max() * 1.18)
    sns.despine(ax=axes[0])

    for bar, value in zip(bars, counts.values):
        pct = value / total * 100.0
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            value + total * 0.015,
            f"{value:,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    axes[1].pie(
        counts.values,
        labels=[f"Retained\n({counts['No']:,})", f"Churned\n({counts['Yes']:,})"],
        autopct="%1.2f%%",
        pctdistance=0.77,
        startangle=90,
        colors=[RETAINED_COLOR, CHURNED_COLOR],
        wedgeprops={"width": 0.45, "edgecolor": "white", "linewidth": 2},
        textprops={"fontsize": 10, "fontweight": "bold"},
    )
    axes[1].set_title(f"Churn vs Retention Share (n = {total:,})")

    fig.suptitle("Overall Customer Churn Overview", fontsize=15, fontweight="bold", y=1.02)
    fig.tight_layout()
    return _save_and_close(fig, output_dir / "01_churn_distribution.png")


def plot_numerical_distributions(df: pd.DataFrame, output_dir: Path) -> Path:
    """Plot histograms with KDE overlays for tenure, MonthlyCharges, and TotalCharges."""
    _apply_clean_style()
    features = [
        ("tenure", "Tenure (Months)", "Customer Tenure Distribution by Churn"),
        ("MonthlyCharges", "Monthly Charges ($)", "Monthly Charges Distribution by Churn"),
        ("TotalCharges", "Total Charges ($)", "Total Charges Distribution by Churn"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    for ax, (col, xlabel, title) in zip(axes, features):
        sns.histplot(
            data=df,
            x=col,
            hue="Churn",
            hue_order=["No", "Yes"],
            palette=CHURN_PALETTE,
            kde=True,
            bins=30,
            alpha=0.45,
            ax=ax,
        )
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Customer Count")
        sns.despine(ax=ax)

    fig.suptitle("Numerical Feature Distributions Segmented by Churn", fontsize=15, fontweight="bold", y=1.03)
    fig.tight_layout()
    return _save_and_close(fig, output_dir / "02_numerical_distributions.png")


def plot_correlation_heatmap(df: pd.DataFrame, output_dir: Path) -> Path:
    """Plot annotated correlation heatmap for numerical variables and ChurnFlag."""
    _apply_clean_style()
    corr_cols = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges", "ChurnFlag"]
    corr = df[corr_cols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)

    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0.0,
        vmin=-1.0,
        vmax=1.0,
        square=True,
        linewidths=0.8,
        cbar_kws={"shrink": 0.8, "label": "Pearson Correlation"},
        ax=ax,
    )
    ax.set_title("Correlation Matrix of Numerical Features and Churn", pad=14)
    fig.tight_layout()
    return _save_and_close(fig, output_dir / "03_correlation_heatmap.png")


def _plot_rate_barh(
    ax: plt.Axes,
    table: pd.DataFrame,
    category_col: str,
    title: str,
    avg_rate_pct: float,
) -> None:
    """Render a clean horizontal churn-rate bar chart with count and rate labels."""
    ordered = table.sort_values("churn_rate_pct", ascending=True)
    y_labels = ordered[category_col].astype(str)
    values = ordered["churn_rate_pct"]
    counts = ordered["customers"]

    colors = [CHURNED_COLOR if val >= avg_rate_pct else RETAINED_COLOR for val in values]
    bars = ax.barh(y_labels, values, color=colors, height=0.58)
    ax.axvline(avg_rate_pct, color=NEUTRAL_COLOR, linestyle="--", linewidth=1.4, label=f"Avg ({avg_rate_pct:.1f}%)")
    ax.set_xlim(0, max(values.max() * 1.34, avg_rate_pct * 1.25))
    ax.set_xlabel("Churn Rate (%)")
    ax.set_title(title)
    ax.legend(loc="lower right", frameon=True)
    sns.despine(ax=ax)

    for bar, rate_val, n_val in zip(bars, values, counts):
        ax.text(
            rate_val + 0.9,
            bar.get_y() + bar.get_height() / 2.0,
            f"{rate_val:.1f}% (n={n_val:,})",
            va="center",
            ha="left",
            fontsize=9.5,
            fontweight="bold",
            bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none", "pad": 1.2},
        )


def plot_contract_and_payment_churn(df: pd.DataFrame, output_dir: Path) -> Path:
    """Plot churn rates across Contract types and PaymentMethod categories."""
    _apply_clean_style()
    avg_rate_pct = float(df["ChurnFlag"].mean() * 100.0)
    contract_tbl = compute_categorical_churn_table(df, "Contract")
    payment_tbl = compute_categorical_churn_table(df, "PaymentMethod")

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    _plot_rate_barh(axes[0], contract_tbl, "Contract", "Churn Rate by Contract Type", avg_rate_pct)
    _plot_rate_barh(axes[1], payment_tbl, "PaymentMethod", "Churn Rate by Payment Method", avg_rate_pct)

    fig.suptitle("Billing & Commitment Drivers of Customer Churn", fontsize=15, fontweight="bold", y=1.02)
    fig.tight_layout()
    return _save_and_close(fig, output_dir / "04_contract_and_payment_churn.png")


def plot_service_adoption_churn(df: pd.DataFrame, output_dir: Path) -> Path:
    """Plot churn rates across InternetService, OnlineSecurity, and TechSupport."""
    _apply_clean_style()
    avg_rate_pct = float(df["ChurnFlag"].mean() * 100.0)
    cols = [
        ("InternetService", "Churn Rate by Internet Service"),
        ("OnlineSecurity", "Churn Rate by Online Security"),
        ("TechSupport", "Churn Rate by Technical Support"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
    for ax, (col, title) in zip(axes, cols):
        tbl = compute_categorical_churn_table(df, col)
        _plot_rate_barh(ax, tbl, col, title, avg_rate_pct)

    fig.suptitle("Service Tier & Support Add-On Impact on Churn", fontsize=15, fontweight="bold", y=1.03)
    fig.tight_layout()
    return _save_and_close(fig, output_dir / "05_internet_security_support_churn.png")


def plot_tenure_and_charges_comparison(df: pd.DataFrame, output_dir: Path) -> Path:
    """Plot churn across tenure bands and compare MonthlyCharges by churn outcome."""
    _apply_clean_style()
    tenure_tbl = compute_categorical_churn_table(df, "TenureBand")
    avg_rate_pct = float(df["ChurnFlag"].mean() * 100.0)

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.5))

    bars = axes[0].bar(
        tenure_tbl["TenureBand"].astype(str),
        tenure_tbl["churn_rate_pct"],
        color=[CHURNED_COLOR if r >= avg_rate_pct else RETAINED_COLOR for r in tenure_tbl["churn_rate_pct"]],
        width=0.55,
    )
    axes[0].axhline(avg_rate_pct, color=NEUTRAL_COLOR, linestyle="--", linewidth=1.4, label=f"Overall Avg ({avg_rate_pct:.1f}%)")
    axes[0].set_title("Churn Rate Across Customer Tenure Cohorts")
    axes[0].set_xlabel("Tenure Cohort")
    axes[0].set_ylabel("Churn Rate (%)")
    axes[0].set_ylim(0, tenure_tbl["churn_rate_pct"].max() * 1.22)
    axes[0].legend(loc="upper right")
    sns.despine(ax=axes[0])

    for bar, rate_val, n_val in zip(bars, tenure_tbl["churn_rate_pct"], tenure_tbl["customers"]):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            rate_val + 1.2,
            f"{rate_val:.1f}%\n(n={n_val:,})",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    charge_groups = [
        df.loc[df["Churn"] == "No", "MonthlyCharges"].to_numpy(),
        df.loc[df["Churn"] == "Yes", "MonthlyCharges"].to_numpy(),
    ]
    box = axes[1].boxplot(
        charge_groups,
        patch_artist=True,
        orientation="vertical",
        widths=0.45,
        medianprops={"color": "#0F172A", "linewidth": 2.0},
        whiskerprops={"color": NEUTRAL_COLOR, "linewidth": 1.3},
        capprops={"color": NEUTRAL_COLOR, "linewidth": 1.3},
        flierprops={"marker": "o", "markersize": 3.5, "alpha": 0.4},
    )
    for patch, color in zip(box["boxes"], [RETAINED_COLOR, CHURNED_COLOR]):
        patch.set_facecolor(color)
        patch.set_alpha(0.85)
        patch.set_edgecolor("#1E293B")
        patch.set_linewidth(1.2)

    medians = df.groupby("Churn")["MonthlyCharges"].median()
    for idx, label in enumerate(["No", "Yes"], start=1):
        axes[1].text(
            idx,
            medians[label] + 2.5,
            f"Median: ${medians[label]:.2f}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color="white",
            bbox={"facecolor": "#0F172A", "alpha": 0.8, "pad": 2.5, "edgecolor": "none"},
        )
    axes[1].set_title("Monthly Charges Comparison by Churn Status")
    axes[1].set_xlabel("Churn Status")
    axes[1].set_ylabel("Monthly Charges ($)")
    axes[1].set_xticks([1, 2])
    axes[1].set_xticklabels(["Retained (No)", "Churned (Yes)"])
    sns.despine(ax=axes[1])

    fig.suptitle("Tenure Lifecycle & Monthly Pricing Analysis", fontsize=15, fontweight="bold", y=1.02)
    fig.tight_layout()
    return _save_and_close(fig, output_dir / "06_tenure_and_charges_comparison.png")


def plot_customer_segmentation(df: pd.DataFrame, output_dir: Path) -> Path:
    """Plot Contract x InternetService churn heatmap and demographic risk breakdown."""
    _apply_clean_style()

    pivot_rate = (
        df.pivot_table(index="Contract", columns="InternetService", values="ChurnFlag", aggfunc="mean")
        .reindex(["Month-to-month", "One year", "Two year"])
        [["Fiber optic", "DSL", "No"]]
        * 100.0
    )
    pivot_count = (
        df.pivot_table(index="Contract", columns="InternetService", values="ChurnFlag", aggfunc="count")
        .reindex(["Month-to-month", "One year", "Two year"])
        [["Fiber optic", "DSL", "No"]]
    )

    annot_labels = np.empty_like(pivot_rate, dtype=object)
    for r in range(pivot_rate.shape[0]):
        for c in range(pivot_rate.shape[1]):
            annot_labels[r, c] = f"{pivot_rate.iloc[r, c]:.1f}%\n(n={int(pivot_count.iloc[r, c]):,})"

    fig, axes = plt.subplots(1, 2, figsize=(16, 5.8))

    sns.heatmap(
        pivot_rate,
        annot=annot_labels,
        fmt="",
        cmap="YlOrRd",
        vmin=0,
        vmax=60,
        linewidths=0.8,
        cbar_kws={"label": "Churn Rate (%)"},
        ax=axes[0],
    )
    axes[0].set_title("Customer Segmentation: Contract x Internet Service")
    axes[0].set_xlabel("Internet Service")
    axes[0].set_ylabel("Contract Type")

    demo_rows = []
    for label, col in [
        ("Senior Citizen", "SeniorStatus"),
        ("Partner", "Partner"),
        ("Dependents", "Dependents"),
        ("Gender", "gender"),
    ]:
        tbl = compute_categorical_churn_table(df, col)
        for _, row in tbl.iterrows():
            demo_rows.append(
                {
                    "Segment": f"{label}: {row[col]}",
                    "churn_rate_pct": float(row["churn_rate_pct"]),
                    "customers": int(row["customers"]),
                }
            )
    demo_df = pd.DataFrame(demo_rows)
    avg_rate_pct = float(df["ChurnFlag"].mean() * 100.0)
    _plot_rate_barh(axes[1], demo_df, "Segment", "Demographic Churn Breakdown", avg_rate_pct)

    fig.suptitle("Customer Segmentation & Demographic Churn Profiles", fontsize=15, fontweight="bold", y=1.02)
    fig.tight_layout()
    return _save_and_close(fig, output_dir / "07_customer_segmentation.png")


def build_plotly_segmentation_figure(df: pd.DataFrame) -> go.Figure:
    """Create an interactive Plotly sunburst showing churn across Contract and InternetService."""
    grouped = (
        df.groupby(["Contract", "InternetService", "Churn"], observed=False)
        .size()
        .reset_index(name="Customers")
    )
    fig = px.sunburst(
        grouped,
        path=["Contract", "InternetService", "Churn"],
        values="Customers",
        color="Churn",
        color_discrete_map={"No": RETAINED_COLOR, "Yes": CHURNED_COLOR, "(?)": "#CBD5E1"},
        title="Interactive Customer Churn Segmentation (Contract -> Internet Service -> Churn)",
    )
    fig.update_traces(textinfo="label+percent parent")
    fig.update_layout(margin={"t": 60, "l": 10, "r": 10, "b": 10}, height=560)
    return fig


def build_plotly_tenure_charges_figure(df: pd.DataFrame) -> go.Figure:
    """Create an interactive Plotly grouped bar chart for Tenure Cohort x Contract churn rate."""
    grouped = (
        df.groupby(["TenureBand", "Contract"], observed=False)["ChurnFlag"]
        .agg(customers="count", churn_rate="mean")
        .reset_index()
    )
    grouped["Churn Rate (%)"] = (grouped["churn_rate"] * 100.0).round(2)
    fig = px.bar(
        grouped,
        x="TenureBand",
        y="Churn Rate (%)",
        color="Contract",
        barmode="group",
        hover_data={"customers": True, "Churn Rate (%)": ":.2f"},
        labels={"TenureBand": "Tenure Cohort", "Contract": "Contract Type"},
        title="Interactive Churn Rate by Tenure Cohort & Contract Type",
    )
    fig.update_layout(height=480, yaxis_title="Churn Rate (%)", xaxis_title="Tenure Cohort")
    return fig


def save_plotly_figures(df: pd.DataFrame, output_dir: Path) -> Path:
    """Export interactive Plotly EDA visualization to HTML inside reports/figures/."""
    output_dir.mkdir(parents=True, exist_ok=True)
    sunburst_fig = build_plotly_segmentation_figure(df)
    output_path = output_dir / "08_interactive_churn_segmentation.html"
    sunburst_fig.write_html(str(output_path), include_plotlyjs="cdn")
    return output_path


def generate_all_eda_figures(
    df: pd.DataFrame | None = None,
    output_dir: Path = FIGURES_DIR,
) -> EDAResults:
    """Run complete EDA analysis and save all Matplotlib, Seaborn, and Plotly figures."""
    eda_df = prepare_eda_dataframe(df)
    results = compute_eda_summary(eda_df)

    saved_paths = [
        plot_churn_distribution(eda_df, output_dir),
        plot_numerical_distributions(eda_df, output_dir),
        plot_correlation_heatmap(eda_df, output_dir),
        plot_contract_and_payment_churn(eda_df, output_dir),
        plot_service_adoption_churn(eda_df, output_dir),
        plot_tenure_and_charges_comparison(eda_df, output_dir),
        plot_customer_segmentation(eda_df, output_dir),
        save_plotly_figures(eda_df, output_dir),
    ]
    results.saved_figures = saved_paths
    return results


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point to execute EDA summary and generate report figures."""
    parser = argparse.ArgumentParser(
        description="Run Phase 3 Exploratory Data Analysis and generate visualizations."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=FIGURES_DIR,
        help="Directory where EDA charts will be saved.",
    )
    args = parser.parse_args(argv)

    results = generate_all_eda_figures(output_dir=args.output_dir)

    print(f"Total Customers    : {results.total_customers:,}")
    print(f"Churned Customers  : {results.churned_customers:,} ({results.churn_rate:.2%})")
    print(f"Retained Customers : {results.retained_customers:,} ({results.retention_rate:.2%})")
    print(f"Saved {len(results.saved_figures)} EDA figures:")
    for fig_path in results.saved_figures:
        print(f"  - {fig_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
