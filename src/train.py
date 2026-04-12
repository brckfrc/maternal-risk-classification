"""
Model training and evaluation module.

Trains 5 classical ML models, evaluates them on the test set,
and generates comparison results and confusion matrices.
"""

from typing import Dict

import numpy as np
from sklearn.pipeline import Pipeline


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
    # TODO: Implement in Phase 4
    print(f"[Training] Module loaded — {len(pipelines)} pipelines received, not yet implemented.")
