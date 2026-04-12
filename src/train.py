"""
Model training and evaluation module.

Trains 5 classical ML models, evaluates them on the test set,
and generates comparison results and confusion matrices.
"""

from typing import Dict
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline

from src.config import (
    CONFUSION_MATRIX_PNG,
    OUTPUT_DIR,
    RESULTS_CSV,
    FEATURE_COLUMNS,
    FEATURE_IMPORTANCE_PNG,
)

# ── Visual settings ──────────────────────────────────────────
RISK_LABELS = ["high risk", "low risk", "mid risk"]  # matches LabelEncoder order
FIGURE_DPI = 150
plt.style.use("seaborn-v0_8-whitegrid")


def train_and_evaluate(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    pipelines: Dict[str, Pipeline],
) -> None:
    """Train all models, evaluate, and save results.

    Args:
        X_train: Training feature matrix.
        X_test: Test feature matrix.
        y_train: Training target vector.
        y_test: Test target vector.
        pipelines: Dictionary mapping model name to sklearn Pipeline.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)

        results = _train_all_models(X_train, X_test, y_train, y_test, pipelines)
        _save_results_table(results)
        _plot_best_confusion_matrix(results, X_test, y_test, pipelines)
        _plot_feature_importance(results, pipelines)


# ── Internal functions ────────────────────────────────────────


def _train_all_models(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    pipelines: Dict[str, Pipeline],
) -> pd.DataFrame:
    """Train each pipeline and collect evaluation metrics.

    Returns:
        DataFrame with one row per model, sorted by Macro F1 descending.
    """
    records = []

    for name, pipeline in pipelines.items():
        print(f"\n  Training: {name}...")

        # Train
        pipeline.fit(X_train, y_train)

        # Predict
        y_pred = pipeline.predict(X_test)

        # Compute metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
        rec = recall_score(y_test, y_pred, average="macro", zero_division=0)
        f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)
        f1_weighted = f1_score(y_test, y_pred, average="weighted", zero_division=0)

        records.append({
            "Model": name,
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1 (Macro)": f1_macro,
            "F1 (Weighted)": f1_weighted,
        })

        # Print classification report for this model
        print(f"  Accuracy: {acc:.4f} | Macro F1: {f1_macro:.4f}")
        print(classification_report(
            y_test, y_pred,
            target_names=RISK_LABELS,
            zero_division=0,
        ))

    # Build DataFrame sorted by Macro F1
    results = pd.DataFrame(records)
    results = results.sort_values("F1 (Macro)", ascending=False).reset_index(drop=True)
    results.index = results.index + 1  # 1-based ranking

    return results


def _save_results_table(results: pd.DataFrame) -> None:
    """Print and save the comparison table."""
    print("-" * 60)
    print("MODEL COMPARISON (sorted by Macro F1)")
    print("-" * 60)

    # Format numeric columns for display
    display_df = results.copy()
    for col in ["Accuracy", "Precision", "Recall", "F1 (Macro)", "F1 (Weighted)"]:
        display_df[col] = display_df[col].map(lambda x: f"{x:.4f}")

    print(display_df.to_string())
    print("-" * 60)

    # Save to CSV
    results.to_csv(RESULTS_CSV, index_label="Rank")
    print(f"\n[Training] Results saved: {RESULTS_CSV.name}")


def _plot_best_confusion_matrix(
    results: pd.DataFrame,
    X_test: np.ndarray,
    y_test: np.ndarray,
    pipelines: Dict[str, Pipeline],
) -> None:
    """Generate confusion matrix heatmap for the best-performing model."""
    best_name = results.iloc[0]["Model"]
    best_f1 = results.iloc[0]["F1 (Macro)"]
    best_pipeline = pipelines[best_name]

    y_pred = best_pipeline.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(7, 6))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=RISK_LABELS,
        yticklabels=RISK_LABELS,
        square=True,
        linewidths=0.5,
        ax=ax,
        cbar_kws={"shrink": 0.8},
    )

    ax.set_title(
        f"Confusion Matrix — {best_name}\n(Macro F1: {best_f1:.4f})",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual", fontsize=12)

    plt.tight_layout()
    fig.savefig(CONFUSION_MATRIX_PNG, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)

    print(f"[Training] Best model: {best_name} (Macro F1: {best_f1:.4f})")
    print(f"[Training] Confusion matrix saved: {CONFUSION_MATRIX_PNG.name}")


def _plot_feature_importance(
    results: pd.DataFrame,
    pipelines: Dict[str, Pipeline],
) -> None:
    """Plot feature importances for the best model if it's tree-based."""
    best_name = results.iloc[0]["Model"]
    best_pipeline = pipelines[best_name]

    # Try to extract the classifier and its feature importances
    try:
        clf = best_pipeline.named_steps["clf"]
        importances = clf.feature_importances_
    except (KeyError, AttributeError):
        print(f"  [Training] Feature importance not supported by {best_name}")
        return

    # Sort importances
    indices = np.argsort(importances)[::-1]
    sorted_features = [FEATURE_COLUMNS[i] for i in indices]
    sorted_importances = importances[indices]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.barh(
        range(len(indices)),
        sorted_importances[::-1],
        align="center",
        color="#3498db"
    )
    
    ax.set_yticks(range(len(indices)))
    ax.set_yticklabels(sorted_features[::-1], fontsize=11)
    ax.set_xlabel("Relative Importance", fontsize=12)
    ax.set_title(f"Feature Importances ({best_name})", fontsize=14, fontweight="bold")
    
    # Add value labels
    for bar in bars:
        width = bar.get_width()
        ax.text(
            width + 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{width:.3f}",
            ha="left",
            va="center",
            fontsize=10
        )

    plt.tight_layout()
    fig.savefig(FEATURE_IMPORTANCE_PNG, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [Training] Feature importance saved: {FEATURE_IMPORTANCE_PNG.name}")
