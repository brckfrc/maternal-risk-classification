"""
Maternal Health Risk Classification
====================================

Entry point for the full ML pipeline.

Usage:
    python main.py

Pipeline steps:
    1. Exploratory Data Analysis (EDA)
    2. Data Preprocessing
    3. Model Training & Evaluation
"""

from src.eda import run_eda
from src.preprocessing import build_pipelines, load_and_prepare_data
from src.train import train_and_evaluate


def main() -> None:
    """Run the complete classification pipeline."""
    print("=" * 60)
    print("Maternal Health Risk Classification")
    print("=" * 60)

    # Step 1: Exploratory Data Analysis
    print("\n[Step 1/3] Running Exploratory Data Analysis...")
    run_eda()

    # Step 2: Data Preprocessing
    print("\n[Step 2/3] Preprocessing data...")
    X_train, X_test, y_train, y_test = load_and_prepare_data()
    pipelines = build_pipelines()

    # Step 3: Model Training & Evaluation
    print("\n[Step 3/3] Training and evaluating models...")
    train_and_evaluate(X_train, X_test, y_train, y_test, pipelines)

    print("\n" + "=" * 60)
    print("Pipeline complete.")
    print("=" * 60)


if __name__ == "__main__":
    main()
