"""
Data preprocessing module.

Handles feature/target separation, encoding, train-test splitting,
and scikit-learn pipeline construction.
"""

from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    DATA_PATH,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    TEST_SIZE,
    RANDOM_STATE,
)


def load_and_prepare_data() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load dataset, encode target, and return stratified train/test splits.

    Returns:
        Tuple of (X_train, X_test, y_train, y_test) as numpy arrays.
    """
    df = pd.read_csv(DATA_PATH)

    # Separate features and target
    X = df[FEATURE_COLUMNS].values
    y_raw = df[TARGET_COLUMN]

    # Encode string labels to integers
    encoder = LabelEncoder()
    y = encoder.fit_transform(y_raw)

    # Print encoding mapping for clarity
    print("[Preprocessing] Label encoding:")
    for i, label in enumerate(encoder.classes_):
        print(f"  {label} → {i}")

    # Stratified train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    print(f"[Preprocessing] Train set: {X_train.shape[0]} samples")
    print(f"[Preprocessing] Test set:  {X_test.shape[0]} samples")

    # Confirm stratification
    train_dist = np.bincount(y_train) / len(y_train) * 100
    test_dist = np.bincount(y_test) / len(y_test) * 100
    print("[Preprocessing] Class proportions preserved:")
    for i, label in enumerate(encoder.classes_):
        print(f"  {label}: train {train_dist[i]:.1f}% | test {test_dist[i]:.1f}%")

    return X_train, X_test, y_train, y_test


def build_pipelines() -> Dict[str, Pipeline]:
    """Build scikit-learn pipelines for all 5 models.

    Models requiring feature scaling (LR, KNN, SVM) are wrapped
    with StandardScaler. Tree-based models (DT, RF) skip scaling.

    Returns:
        Dictionary mapping model name to its Pipeline.
    """
    pipelines = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                max_iter=1000,
                random_state=RANDOM_STATE,
            )),
        ]),
        "K-Nearest Neighbors": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier()),
        ]),
        "Support Vector Machine": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(
                random_state=RANDOM_STATE,
            )),
        ]),
        "Decision Tree": Pipeline([
            ("clf", DecisionTreeClassifier(
                random_state=RANDOM_STATE,
            )),
        ]),
        "Random Forest": Pipeline([
            ("clf", RandomForestClassifier(
                random_state=RANDOM_STATE,
            )),
        ]),
    }

    print(f"[Preprocessing] Built {len(pipelines)} pipelines:")
    for name, pipe in pipelines.items():
        steps = " → ".join(step[0] for step in pipe.steps)
        print(f"  {name}: {steps}")

    return pipelines
