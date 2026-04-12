"""
Maternal Health Risk Classification
====================================

Entry point for the full ML pipeline.

Usage:
    python main.py

Pipeline steps:
    1. Exploratory Data Analysis (EDA)
    2. Data Preprocessing
    3. Model Training & Evaluation (default parameters)
    4. Optimization & Comparison (cross-validation + GridSearchCV)
"""

from src.eda import run_eda
from src.optimize import run_optimization
from src.preprocessing import build_pipelines, load_and_prepare_data
from src.train import train_and_evaluate


def main() -> None:
    """Run the complete classification pipeline."""
    print("=" * 60)
    print("Maternal Health Risk Classification")
    print("=" * 60)

    # Step 1: Exploratory Data Analysis
    print("\n[Step 1/4] Running Exploratory Data Analysis...")
    run_eda()

    # Step 2: Data Preprocessing
    print("\n[Step 2/4] Preprocessing data...")
    X_train, X_test, y_train, y_test = load_and_prepare_data()
    pipelines = build_pipelines()

    # Step 3: Model Training & Evaluation (default params)
    print("\n[Step 3/4] Training and evaluating models (default)...")
    train_and_evaluate(X_train, X_test, y_train, y_test, pipelines)

    # Step 4: Optimization — Cross-validation + GridSearchCV
    print("\n[Step 4/4] Optimizing models...")
    pipelines_fresh = build_pipelines()  # fresh untrained copies for CV
    run_optimization(X_train, X_test, y_train, y_test, pipelines_fresh)

    print("\n" + "=" * 60)
    print("Pipeline complete.")
    print("=" * 60)


if __name__ == "__main__":
    main()
