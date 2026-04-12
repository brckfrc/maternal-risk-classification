"""
Exploratory Data Analysis module.

Performs initial data inspection and generates visualizations
for the Maternal Health Risk dataset.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import (
    DATA_PATH,
    OUTPUT_DIR,
    TARGET_COLUMN,
    FEATURE_COLUMNS,
    CLASS_DISTRIBUTION_PNG,
    CORRELATION_MATRIX_PNG,
    FEATURE_DISTRIBUTIONS_PNG,
)

# ── Visual settings ──────────────────────────────────────────
RISK_ORDER = ["low risk", "mid risk", "high risk"]
RISK_COLORS = {"low risk": "#2ecc71", "mid risk": "#f39c12", "high risk": "#e74c3c"}
RISK_PALETTE = [RISK_COLORS[r] for r in RISK_ORDER]
FIGURE_DPI = 150
plt.style.use("seaborn-v0_8-whitegrid")


def run_eda() -> None:
    """Run the full exploratory data analysis pipeline.

    Steps:
        1. Load and inspect dataset (shape, types, missing values)
        2. Plot target class distribution
        3. Plot feature distributions grouped by risk level
        4. Plot feature correlation heatmap

    All plots are saved to the outputs/ directory.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH)

    _inspect_data(df)
    _plot_class_distribution(df)
    _plot_feature_distributions(df)
    _plot_correlation_matrix(df)

    print("[EDA] All visualizations saved to outputs/")


# ── Internal functions ────────────────────────────────────────


def _inspect_data(df: pd.DataFrame) -> None:
    """Print dataset summary statistics to the console."""
    print("-" * 60)
    print("DATASET INSPECTION")
    print("-" * 60)

    print(f"\nShape: {df.shape[0]} rows × {df.shape[1]} columns\n")

    print("Columns and dtypes:")
    for col in df.columns:
        print(f"  {col:<15} {str(df[col].dtype)}")

    print(f"\nFirst 10 rows:\n{df.head(10).to_string()}\n")

    print(f"Statistical summary:\n{df.describe().to_string()}\n")

    # Missing values
    missing = df.isnull().sum()
    total_missing = missing.sum()
    print(f"Missing values: {total_missing}")
    if total_missing > 0:
        print(missing[missing > 0])

    # Duplicates
    n_dups = df.duplicated().sum()
    print(f"Duplicate rows: {n_dups}")

    # Target distribution
    print(f"\nTarget variable ({TARGET_COLUMN}) distribution:")
    counts = df[TARGET_COLUMN].value_counts()
    total = len(df)
    for label in RISK_ORDER:
        count = counts.get(label, 0)
        pct = count / total * 100
        print(f"  {label:<12} {count:>5}  ({pct:.1f}%)")

    print("-" * 60)


def _plot_class_distribution(df: pd.DataFrame) -> None:
    """Generate and save a bar chart of target class distribution."""
    fig, ax = plt.subplots(figsize=(7, 5))

    counts = df[TARGET_COLUMN].value_counts().reindex(RISK_ORDER)
    bars = ax.bar(RISK_ORDER, counts, color=RISK_PALETTE, edgecolor="white", width=0.6)

    # Add count labels on each bar
    for bar, count in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 8,
            str(count),
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=12,
        )

    ax.set_title("Target Class Distribution", fontsize=14, fontweight="bold")
    ax.set_xlabel("Risk Level", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_ylim(0, counts.max() * 1.15)

    plt.tight_layout()
    fig.savefig(CLASS_DISTRIBUTION_PNG, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"[EDA] Saved: {CLASS_DISTRIBUTION_PNG.name}")


def _plot_feature_distributions(df: pd.DataFrame) -> None:
    """Generate and save boxplots of each feature grouped by risk level."""
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()

    for i, feature in enumerate(FEATURE_COLUMNS):
        sns.boxplot(
            data=df,
            x=TARGET_COLUMN,
            y=feature,
            hue=TARGET_COLUMN,
            order=RISK_ORDER,
            hue_order=RISK_ORDER,
            palette=RISK_COLORS,
            legend=False,
            ax=axes[i],
            width=0.5,
            fliersize=3,
        )
        axes[i].set_title(feature, fontsize=12, fontweight="bold")
        axes[i].set_xlabel("")
        axes[i].set_ylabel("")

    fig.suptitle(
        "Feature Distributions by Risk Level", fontsize=14, fontweight="bold", y=1.01
    )
    plt.tight_layout()
    fig.savefig(FEATURE_DISTRIBUTIONS_PNG, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"[EDA] Saved: {FEATURE_DISTRIBUTIONS_PNG.name}")


def _plot_correlation_matrix(df: pd.DataFrame) -> None:
    """Generate and save a correlation heatmap of numeric features."""
    fig, ax = plt.subplots(figsize=(8, 6))

    corr = df[FEATURE_COLUMNS].corr()

    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdYlBu_r",
        center=0,
        square=True,
        linewidths=0.5,
        ax=ax,
        vmin=-1,
        vmax=1,
        cbar_kws={"shrink": 0.8},
    )

    ax.set_title("Feature Correlation Matrix", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(CORRELATION_MATRIX_PNG, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"[EDA] Saved: {CORRELATION_MATRIX_PNG.name}")
