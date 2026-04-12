"""
Model optimization module.

Performs cross-validation on default models, tunes hyperparameters
via GridSearchCV, and generates a before/after comparison.
"""

from typing import Dict
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import f1_score

from src.config import (
    CV_RESULTS_CSV,
    MODEL_COMPARISON_CSV,
    MODEL_COMPARISON_PNG,
    OUTPUT_DIR,
    RANDOM_STATE,
    RESULTS_CSV,
)

# ── Settings ──────────────────────────────────────────────────
N_FOLDS = 5
FIGURE_DPI = 150
plt.style.use("seaborn-v0_8-whitegrid")


def run_optimization(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    pipelines: Dict[str, Pipeline],
) -> None:
    """Run cross-validation, hyperparameter tuning, and comparison.

    Args:
        X_train: Training feature matrix.
        X_test: Test feature matrix.
        y_train: Training target vector.
        y_test: Test target vector.
        pipelines: Dictionary of default (untrained) pipelines.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        warnings.filterwarnings("ignore", category=UserWarning)

        # Step 1: Cross-validation on default models
        cv_results = _cross_validate_defaults(X_train, y_train, pipelines)

        # Step 2: GridSearchCV tuning
        tuned_results = _tune_hyperparameters(X_train, X_test, y_train, y_test)

        # Step 3: Before vs After comparison
        _build_comparison(tuned_results)


# ── Internal functions ────────────────────────────────────────


def _cross_validate_defaults(
    X_train: np.ndarray,
    y_train: np.ndarray,
    pipelines: Dict[str, Pipeline],
) -> pd.DataFrame:
    """Run stratified k-fold cross-validation on default pipelines."""
    print("\n  Cross-validating default models (5-fold)...")

    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    records = []

    for name, pipeline in pipelines.items():
        scores = cross_val_score(
            pipeline, X_train, y_train,
            cv=cv,
            scoring="f1_macro",
            n_jobs=-1,
        )
        records.append({
            "Model": name,
            "CV Mean F1": scores.mean(),
            "CV Std F1": scores.std(),
            "CV Scores": ", ".join(f"{s:.4f}" for s in scores),
        })
        print(f"    {name}: {scores.mean():.4f} ± {scores.std():.4f}")

    cv_df = pd.DataFrame(records)
    cv_df.to_csv(CV_RESULTS_CSV, index=False)
    print(f"\n  [Optimize] CV results saved: {CV_RESULTS_CSV.name}")

    return cv_df


def _tune_hyperparameters(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
) -> pd.DataFrame:
    """Tune each model with GridSearchCV and evaluate on test set."""
    print("\n  Tuning hyperparameters with GridSearchCV...")

    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    # Define pipelines with parameter grids
    search_configs = {
        "Logistic Regression": {
            "pipeline": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
            ]),
            "params": {
                "clf__C": [0.01, 0.1, 1, 10, 100],
            },
        },
        "K-Nearest Neighbors": {
            "pipeline": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", KNeighborsClassifier()),
            ]),
            "params": {
                "clf__n_neighbors": [3, 5, 7, 9, 11],
                "clf__weights": ["uniform", "distance"],
            },
        },
        "Support Vector Machine": {
            "pipeline": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", SVC(random_state=RANDOM_STATE)),
            ]),
            "params": {
                "clf__C": [0.1, 1, 10],
                "clf__kernel": ["rbf", "linear"],
            },
        },
        "Decision Tree": {
            "pipeline": Pipeline([
                ("clf", DecisionTreeClassifier(random_state=RANDOM_STATE)),
            ]),
            "params": {
                "clf__max_depth": [3, 5, 10, 15, None],
                "clf__min_samples_split": [2, 5, 10],
            },
        },
        "Random Forest": {
            "pipeline": Pipeline([
                ("clf", RandomForestClassifier(random_state=RANDOM_STATE)),
            ]),
            "params": {
                "clf__n_estimators": [50, 100, 200],
                "clf__max_depth": [5, 10, 15, None],
            },
        },
    }

    records = []

    for name, config in search_configs.items():
        print(f"\n    Tuning: {name}...")

        grid = GridSearchCV(
            config["pipeline"],
            config["params"],
            cv=cv,
            scoring="f1_macro",
            n_jobs=-1,
            refit=True,
        )
        grid.fit(X_train, y_train)

        # Evaluate best model on test set
        y_pred = grid.predict(X_test)
        test_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)

        # Format best params for display
        best_params = {k.replace("clf__", ""): v for k, v in grid.best_params_.items()}

        records.append({
            "Model": name,
            "Tuned F1 (Test)": test_f1,
            "Best CV F1": grid.best_score_,
            "Best Params": str(best_params),
        })

        print(f"    Best params: {best_params}")
        print(f"    Best CV F1: {grid.best_score_:.4f} | Test F1: {test_f1:.4f}")

    return pd.DataFrame(records)


def _build_comparison(tuned_df: pd.DataFrame) -> None:
    """Build and save the before/after comparison table and chart."""
    print("\n  Building before/after comparison...")

    # Load default results from Phase 4
    default_df = pd.read_csv(RESULTS_CSV)

    # Merge default and tuned results
    comparison = default_df[["Model", "F1 (Macro)"]].copy()
    comparison = comparison.rename(columns={"F1 (Macro)": "Default F1"})
    comparison = comparison.merge(
        tuned_df[["Model", "Tuned F1 (Test)", "Best Params"]],
        on="Model",
    )
    comparison["Δ Improvement"] = comparison["Tuned F1 (Test)"] - comparison["Default F1"]
    comparison = comparison.sort_values("Tuned F1 (Test)", ascending=False).reset_index(drop=True)
    comparison.index = comparison.index + 1

    # Print
    print("\n" + "-" * 70)
    print("BEFORE vs AFTER COMPARISON")
    print("-" * 70)

    display_df = comparison[["Model", "Default F1", "Tuned F1 (Test)", "Δ Improvement"]].copy()
    for col in ["Default F1", "Tuned F1 (Test)", "Δ Improvement"]:
        display_df[col] = display_df[col].map(lambda x: f"{x:+.4f}" if col == "Δ Improvement" else f"{x:.4f}")
    print(display_df.to_string())
    print("-" * 70)

    # Save
    comparison.to_csv(MODEL_COMPARISON_CSV, index_label="Rank")
    print(f"\n  [Optimize] Comparison saved: {MODEL_COMPARISON_CSV.name}")

    # Plot
    _plot_comparison(comparison)


def _plot_comparison(comparison: pd.DataFrame) -> None:
    """Generate a grouped bar chart: Default vs Tuned F1 for each model."""
    fig, ax = plt.subplots(figsize=(10, 6))

    models = comparison["Model"]
    x = np.arange(len(models))
    width = 0.35

    bars_default = ax.bar(
        x - width / 2, comparison["Default F1"], width,
        label="Default", color="#95a5a6", edgecolor="white",
    )
    bars_tuned = ax.bar(
        x + width / 2, comparison["Tuned F1 (Test)"], width,
        label="Tuned (GridSearchCV)", color="#2ecc71", edgecolor="white",
    )

    # Add value labels
    for bar in bars_default:
        ax.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
            f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=9,
        )
    for bar in bars_tuned:
        ax.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
            f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold",
        )

    ax.set_ylabel("Macro F1-Score", fontsize=12)
    ax.set_title("Model Performance: Default vs Tuned", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=15, ha="right", fontsize=10)
    ax.legend(fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.axhline(y=0.8, color="#e74c3c", linestyle="--", alpha=0.3, label="_nolegend_")

    plt.tight_layout()
    fig.savefig(MODEL_COMPARISON_PNG, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [Optimize] Comparison chart saved: {MODEL_COMPARISON_PNG.name}")
