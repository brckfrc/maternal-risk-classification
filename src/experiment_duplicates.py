"""
Duplicate Removal Experiment.

This script tests how dropping duplicate rows from the dataset affects
model performance, without modifying the main workflow.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import f1_score

from src.config import DATA_PATH, TARGET_COLUMN, FEATURE_COLUMNS, TEST_SIZE, RANDOM_STATE, RESULTS_CSV
from src.preprocessing import build_pipelines


def run_experiment() -> None:
    print("-" * 60)
    print("DUPLICATE REMOVAL EXPERIMENT")
    print("-" * 60)

    # 1. Load data
    df = pd.read_csv(DATA_PATH)
    orig_len = len(df)
    
    # 2. Drop duplicates
    df_clean = df.drop_duplicates()
    clean_len = len(df_clean)
    
    print(f"Original dataset: {orig_len} rows")
    print(f"Deduplicated dataset: {clean_len} rows (dropped {orig_len - clean_len} duplicates)\n")

    # 3. Prepare data
    X = df_clean[FEATURE_COLUMNS].values
    y_raw = df_clean[TARGET_COLUMN]

    encoder = LabelEncoder()
    y = encoder.fit_transform(y_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    print(f"New train set: {len(X_train)} samples | Test set: {len(X_test)} samples\n")
    print("Training models on deduplicated data...")

    # 4. Train and collect results
    pipelines = build_pipelines()
    records = []

    import warnings
    from sklearn.exceptions import ConvergenceWarning
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        warnings.filterwarnings("ignore", category=UserWarning)

        for name, pipeline in pipelines.items():
            pipeline.fit(X_train, y_train)
            y_pred = pipeline.predict(X_test)
            test_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
            records.append({"Model": name, "Dedup F1": test_f1})

    dedup_results = pd.DataFrame(records)

    # 5. Load original results to compare
    try:
        orig_results = pd.read_csv(RESULTS_CSV)
        comparison = orig_results[["Model", "F1 (Macro)"]].copy()
        comparison = comparison.rename(columns={"F1 (Macro)": "Original F1"})
        comparison = comparison.merge(dedup_results, on="Model")
        comparison["F1 Diff"] = comparison["Dedup F1"] - comparison["Original F1"]
        
        comparison = comparison.sort_values("Original F1", ascending=False).reset_index(drop=True)
        
        print("\nCOMPARISON RESULTS:")
        display_df = comparison.copy()
        for col in ["Original F1", "Dedup F1", "F1 Diff"]:
            display_df[col] = display_df[col].map(lambda x: f"{x:+.4f}" if col == "F1 Diff" else f"{x:.4f}")
        print(display_df.to_string(index=False))

    except FileNotFoundError:
        print("\nOriginal results not found. Make sure to run main.py first.")
        print(dedup_results)


if __name__ == "__main__":
    run_experiment()
