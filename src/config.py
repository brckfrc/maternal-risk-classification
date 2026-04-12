"""
Central configuration for the Maternal Health Risk Classification project.

All constants, file paths, and shared parameters are defined here.
No magic numbers should appear in other modules.
"""

from pathlib import Path

# ── Project root ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ── Data paths ────────────────────────────────────────────────
DATA_DIR = PROJECT_ROOT / "data"
DATA_PATH = DATA_DIR / "maternal_health_risk.csv"

# ── Output paths ──────────────────────────────────────────────
OUTPUT_DIR = PROJECT_ROOT / "outputs"
RESULTS_CSV = OUTPUT_DIR / "model_results.csv"
CONFUSION_MATRIX_PNG = OUTPUT_DIR / "confusion_matrix.png"
CLASS_DISTRIBUTION_PNG = OUTPUT_DIR / "class_distribution.png"
CORRELATION_MATRIX_PNG = OUTPUT_DIR / "correlation_matrix.png"
FEATURE_DISTRIBUTIONS_PNG = OUTPUT_DIR / "feature_distributions.png"
CV_RESULTS_CSV = OUTPUT_DIR / "cv_results.csv"
MODEL_COMPARISON_CSV = OUTPUT_DIR / "model_comparison.csv"
MODEL_COMPARISON_PNG = OUTPUT_DIR / "model_comparison.png"
FEATURE_IMPORTANCE_PNG = OUTPUT_DIR / "feature_importance.png"

# ── Dataset schema ────────────────────────────────────────────
TARGET_COLUMN = "RiskLevel"
FEATURE_COLUMNS = [
    "Age",
    "SystolicBP",
    "DiastolicBP",
    "BS",
    "BodyTemp",
    "HeartRate",
]

# ── Train/test split ─────────────────────────────────────────
TEST_SIZE = 0.2
RANDOM_STATE = 42

# ── Model names (for display and iteration) ──────────────────
MODEL_NAMES = [
    "Logistic Regression",
    "K-Nearest Neighbors",
    "Support Vector Machine",
    "Decision Tree",
    "Random Forest",
]
