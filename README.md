# Maternal Health Risk Classification

[![License](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?style=flat&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)

An end-to-end Machine Learning pipeline predicting maternal health risk levels (Low, Mid, High) based on clinical data. 

This repository contains the complete workflow from raw dataset acquisition and exploratory data analysis (EDA) to rigorous scikit-learn preprocessing pipelines, hyperparameter tuning, and comprehensive final reporting.

---

## Project Overview

- **Objective:** Classify maternal health risks using clinical vitals (Age, Systolic/Diastolic BP, Blood Sugar, Body Temperature, Heart Rate).
- **Dataset:** [Maternal Health Risk Dataset](https://archive.ics.uci.edu/dataset/863/maternal+health+risk) from the UCI Machine Learning Repository (1,014 instances, 6 features).
- **Best Model:** `Random Forest` (Macro F1: ~0.87)
- **Methodology Highlights:** 
  - Strict prevention of data leakage via scaling inside `sklearn.pipeline.Pipeline`.
  - 5-Fold Stratified Cross-Validation for robust performance tracking.
  - Hyperparameter tuning (`GridSearchCV`) with Before & After comparisons.
  - Detailed duplicate record robustness check.

> **Note:** For a deep dive into the clinical interpretation of the models, feature correlations, and advanced discussion on duplicate robustness checks, please read the full academic report:
> [**Final Project Report (report/final_report.md)**](report/final_report.md)

---

## How to Run

### 1. Prerequisites
Ensure you have `python3` (ideally 3.9+) installed on your machine.

### 2. Setup Virtual Environment
It is highly recommended to isolate the project dependencies using a virtual environment:

```bash
# Clone the repository
git clone git@github.com:brckfrc/maternal-risk-classification.git
cd maternal-risk-classification

# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Run the Full ML Pipeline
The entire machine learning flow is orchestrated by a single entry point script.

```bash
python main.py
```

**Executing this command will chronologically trigger:**
1. **EDA (`src/eda.py`):** Generates target distributions, feature range boxplots, and correlation matrices.
2. **Preprocessing (`src/preprocessing.py`):** Loads the UCI dataset online, encodes target labels, splits training/test sets, and builds preprocessing pipelines.
3. **Training (`src/train.py`):** Trains 5 default models (`LogisticRegression`, `KNN`, `SVM`, `DecisionTree`, `RandomForest`), evaluating precision, recall, and Macro F1.
4. **Optimization (`src/optimize.py`):** Evaluates default models using 5-Fold CV, tunes algorithms with `GridSearchCV`, and drafts a before/after improvement analysis.

All tabular results (CSVs) and charts (PNGs) will be automatically generated inside the `outputs/` folder.

---

## Key Results

| Rank | Model | Accuracy | F1 (Macro) |
|---|---|---|---|
| 1 | **Random Forest** | `0.8621` | `0.8698` |
| 2 | **Decision Tree** | `0.8424` | `0.8518` |
| 3 | **SVM** | `0.7241` | `0.7185` |
| 4 | **KNN** (Tuned) | `0.8382` | `0.8382` |
| 5 | **Logistic Regression** | `0.6207` | `0.6101` |

Random Forest demonstrated superior capability in interpreting the non-linear thresholds of clinical measurements like Blood Pressure and Sugar Levels without extensive hyperparameter optimization. Distance-based methods like KNN benefited significantly (+0.16 Macro F1) from distance-weight optimization.

<div align="center">
  <img src="outputs/model_comparison.png" alt="Model Comparison" width="600px"/>
</div>

### Feature Importance & Model Interpretability
For our best performing model (Random Forest), **Blood Sugar (BS)** was identified as the most critical determinant of maternal health risk, followed by Systolic Blood Pressure and Age. This confirms the critical role of diabetic indicators in pregnancy risk profiling.

<div align="center">
  <img src="outputs/feature_importance.png" alt="Feature Importance" width="600px"/>
</div>

### Confusion Matrix
The confusion matrix below illustrates the Random Forest's actual vs. predicted classifications. It distinctly isolates high-risk cases with high accuracy, while occasionally confusing boundary cases between low and mid-risk profiles.

<div align="center">
  <img src="outputs/confusion_matrix.png" alt="Confusion Matrix" width="400px"/>
</div>

### Robustness Check (Data Duplication)
An independent experiment (`src/experiment_duplicates.py`) was conducted to evaluate model resilience against identical data points. Removing exact duplicate records resulted in a substantial performance drop (dropping back to ~0.55 F1), indicating that repeated observations lead to overly optimistic estimations under randomized splits. This adds a critical layer of real-world generalization awareness to the project.

---

## Project Structure

```text
maternal-risk-classification/
├── data/                  # Downloaded raw dataset
├── docs/                  # Project tracking & roadmap
├── outputs/               # Auto-generated CSVs and PNG matrices
├── report/                # Final academic discussion report
├── src/
│   ├── config.py                 # Centralized variables & seeds
│   ├── eda.py                    # Plotting & descriptive stats
│   ├── preprocessing.py          # Sklearn Pipeline builds
│   ├── train.py                  # Default training & eval loop
│   ├── optimize.py               # GridSearchCV & CV checks
│   └── experiment_duplicates.py  # Robustness analysis dropping duplicates
│
├── main.py                # Pipeline orchestrator
└── requirements.txt       # Project dependencies
```

---

## License
The code in this repository is licensed under the **MIT License**.
The Maternal Health Risk dataset is sourced from the UCI Machine Learning Repository and is licensed under the **Creative Commons Attribution 4.0 International (CC BY 4.0)** license.
