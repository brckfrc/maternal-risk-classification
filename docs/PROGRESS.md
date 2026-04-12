# Maternal Health Risk Classification — Progress Tracker

> **Project:** Comparing 5 classical ML algorithms on the UCI Maternal Health Risk dataset  
> **Goal:** Multi-class classification of maternal health risk levels (low / mid / high)  
> **Stack:** Python 3.x · pandas · numpy · scikit-learn · matplotlib · seaborn  
> **Environment:** VS Code · GitHub  
> **Started:** 2026-04-04

---

## Phase 0: Project Setup

- [x] Initialize project directory structure
  - [x] Create `data/` directory
  - [x] Create `src/` directory
  - [x] Create `outputs/` directory
  - [x] Create `report/` directory
- [x] Create `requirements.txt` with dependencies (pandas, numpy, scikit-learn, matplotlib, seaborn, ucimlrepo)
- [x] Create and activate virtual environment (`.venv`)
- [x] Install dependencies via `pip install -r requirements.txt`
- [x] Create `AGENTS.md` with coding agent constraints (English-only, licensing, conventions)
- [x] Create `README.md` with project description, dataset citation, dual license notice (English)
- [x] Create `main.py` entry point with modular pipeline architecture
- [x] Create `src/config.py` with centralized constants and paths
- [x] Create stub modules (`src/eda.py`, `src/preprocessing.py`, `src/train.py`)
- [x] Update `.gitignore` (Python caches, venv, IDE, OS files)
- [x] Verify Python environment is working (Python 3.9.6, all imports OK)

---

## Phase 1: Data Acquisition

- [x] Download UCI Maternal Health Risk dataset
  - Source: https://archive.ics.uci.edu/dataset/863/maternal+health+risk
  - Downloaded via `kagglehub` (UCI site was down; same dataset, CC BY 4.0)
- [x] Save raw data to `data/maternal_health_risk.csv`
- [x] Verify file integrity: 1014 rows × 7 columns, no missing values, UTF-8 encoding
  - Target distribution: low risk (406), mid risk (336), high risk (272)

---

## Phase 2: Exploratory Data Analysis (EDA)

### 2.1 — Initial Inspection (`src/eda.py`)

- [x] Load dataset with pandas
- [x] Print basic info:
  - [x] `df.shape` — 1014 rows × 7 columns
  - [x] `df.columns` — Age, SystolicBP, DiastolicBP, BS, BodyTemp, HeartRate, RiskLevel
  - [x] `df.dtypes` — 4 int64, 2 float64, 1 object
  - [x] `df.head(10)` — first rows
  - [x] `df.describe()` — statistical summary
- [x] Check for missing values: 0 missing
- [x] Check for duplicate rows: 562 duplicates found (kept as-is — likely repeated measurements)
- [x] Inspect target variable distribution: low risk 406 (40%), mid risk 336 (33.1%), high risk 272 (26.8%)

### 2.2 — Visualizations

- [x] Class distribution bar chart → `outputs/class_distribution.png`
- [x] Feature distributions (boxplots by risk level) → `outputs/feature_distributions.png`
- [x] Correlation heatmap → `outputs/correlation_matrix.png`
- [x] Boxplots grouped by risk level show clear discrimination for BS, SystolicBP, DiastolicBP

### 2.3 — EDA Summary Notes

- [x] Document key findings:
  - Dataset is small-to-medium (1014 samples), well-suited for classical ML
  - Moderate class imbalance: low risk dominant (40%), high risk smallest (26.8%)
  - Most discriminative features: BS (blood sugar), SystolicBP, DiastolicBP — clear separation by risk level
  - SystolicBP and DiastolicBP are highly correlated (0.79) — expected for blood pressure
  - BodyTemp and HeartRate show weaker discrimination
  - 562 duplicate rows — common in clinical data with repeated measurements

---

## Phase 3: Preprocessing (`src/preprocessing.py`)

### 3.1 — Feature / Target Separation

- [x] Separate features `X` (6 columns) and target `y` (`RiskLevel`)
- [x] Encode target variable with LabelEncoder: high risk → 0, low risk → 1, mid risk → 2
- [x] Feature matrix shape: (1014, 6)

### 3.2 — Train-Test Split

- [x] Apply `train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)`
- [x] Stratification confirmed — class proportions preserved within ±0.3%
- [x] Train set: 811 samples | Test set: 203 samples

### 3.3 — Pipeline Construction

- [x] Build 5 pipelines:
  - [x] Pipeline 1: `StandardScaler` → `LogisticRegression` (max_iter=1000)
  - [x] Pipeline 2: `StandardScaler` → `KNeighborsClassifier`
  - [x] Pipeline 3: `StandardScaler` → `SVC`
  - [x] Pipeline 4: `DecisionTreeClassifier` (no scaler)
  - [x] Pipeline 5: `RandomForestClassifier` (no scaler)
- [x] Stored in dict: `{name: Pipeline}` — returned by `build_pipelines()`

---

## Phase 4: Model Training & Evaluation (`src/train.py`)

### 4.1 — Training Loop

- [x] Iterate over all 5 pipelines
- [x] For each model:
  - [x] `pipeline.fit(X_train, y_train)`
  - [x] `y_pred = pipeline.predict(X_test)`
  - [x] Compute metrics:
    - [x] Accuracy
    - [x] Precision (macro)
    - [x] Recall (macro)
    - [x] F1-score (macro)
    - [x] F1-score (weighted)
  - [x] Print `classification_report`

### 4.2 — Results Table

- [x] Collect all metrics into a pandas DataFrame
- [x] Sort by Macro F1-score (descending)
- [x] Print formatted table to console
- [x] Save to `outputs/model_results.csv`
- [x] Results: RF (0.87) > DT (0.85) > SVM (0.72) > KNN (0.68) > LR (0.61)

### 4.3 — Confusion Matrix

- [x] Best model: Random Forest (Macro F1: 0.8698)
- [x] Generated confusion matrix using `seaborn.heatmap`
- [x] Saved to `outputs/confusion_matrix.png`
- [x] Key observation: low risk ↔ mid risk most confused (16 low→mid, 7 mid→low)

### 4.4 — Optional: Confusion matrices for all models

- [ ] Generate comparison grid of all 5 confusion matrices (deferred)

---

## Phase 5: Optimization & Comparison (`src/optimize.py`)

### 5.1 — Cross-Validation (Baseline)

- [x] Run 5-fold stratified cross-validation on all 5 default models
- [x] Compute mean ± std of Macro F1:
  - RF: 0.8287 ± 0.0130 | DT: 0.8015 ± 0.0254 | KNN: 0.6850 ± 0.0408 | SVM: 0.6830 ± 0.0330 | LR: 0.6068 ± 0.0162
- [x] CV results consistent with single-split results — RF and DT dominate
- [x] Save cross-validation scores to `outputs/cv_results.csv`

### 5.2 — Hyperparameter Tuning (GridSearchCV)

- [x] Define parameter grids:
  - [x] Logistic Regression: `C` → best: 0.01
  - [x] KNN: `n_neighbors`, `weights` → best: n=11, distance-weighted
  - [x] SVM: `C`, `kernel` → best: C=10, rbf
  - [x] Decision Tree: `max_depth`, `min_samples_split` → best: depth=15, split=2
  - [x] Random Forest: `n_estimators`, `max_depth` → best: n=100, depth=None (default)
- [x] Run `GridSearchCV` (5-fold, scoring=f1_macro) for each model
- [x] Print best parameters for each model
- [x] Evaluate tuned models on the test set

### 5.3 — Before vs After Comparison

- [x] Build comparison DataFrame: Default F1 vs Tuned F1 vs Δ Improvement
- [x] Save to `outputs/model_comparison.csv`
- [x] Generate before/after bar chart → `outputs/model_comparison.png`
- [x] Key finding: **KNN improved dramatically (+16%)**, others stayed similar
- [x] RF and DT defaults were already near-optimal

### 5.4 — Update main.py

- [x] Add Step 4 to `main.py`: optimization (calls `optimize.py`)
- [x] Full pipeline runs cleanly: EDA → Preprocessing → Training → Optimization
- [x] Suppressed RuntimeWarning from LogisticRegression matmul

---

## Phase 6: Analysis & Interpretation

- [x] Write interpretation of results:
  - [x] Which model performed best and why: Random Forest (0.87) due to its ensemble nature handling non-linear combinations of features well.
  - [x] Which model performed worst and why: Logistic Regression (0.61) due to the non-linear relationship between features and risk levels.
  - [x] Tree-based vs. linear/distance-based comparison: Trees (RF, DT) significantly outperformed distance/linear (SVM, KNN, LR).
  - [x] Class-level performance observations: Mid-risk and low-risk classes are the most confused.
  - [x] Impact of hyperparameter tuning: Huge impact on KNN (+16%), marginal/none on trees.
- [x] Document limitations:
  - [x] Small dataset (~1K samples)
  - [x] Only classical ML (no deep learning)
  - [x] Robustness check: 562 duplicate rows likely inflate performance metrics (tested removal, performance drops to ~0.55).
  - [x] Limited real-world generalizability without deduplication.

---

## Phase 7: Report Writing

- [ ] Draft report in `report/vize_raporu.md`
  - [ ] Title: "Maternal Health Risk Classification Using Five Machine Learning Algorithms"
  - [ ] Section 1: Objective
  - [ ] Section 2: Dataset description
  - [ ] Section 3: Methodology (algorithms, preprocessing, pipeline)
  - [ ] Section 4: Evaluation metrics
  - [ ] Section 5: Results — Default (table + confusion matrix)
  - [ ] Section 6: Hyperparameter Optimization — Before/After comparison
  - [ ] Section 7: Conclusion & Limitations
- [ ] Embed output images (confusion matrix, class distribution, comparison chart)
- [ ] Proofread and finalize

---

## Phase 8: Repository Finalization

- [ ] Polish `README.md`:
  - [ ] Project title and description
  - [ ] Dataset source and citation
  - [ ] How to run (setup + execution instructions)
  - [ ] Results summary (table or screenshot)
  - [ ] License
- [ ] Update `.gitignore` (Python caches, virtual env, IDE files)
- [ ] Final commit with clean history
- [ ] Verify all outputs are generated and saved
- [ ] Push to GitHub

---

## Phase 9: Optional Enhancements (Bonus)

- [ ] Feature importance analysis (Random Forest / Decision Tree)
- [ ] SHAP values for model explainability
- [ ] ROC curves (one-vs-rest for multi-class)
- [ ] Learning curves to detect overfitting
- [ ] Advanced feature engineering

---

## Quick Reference

| File | Purpose |
|------|---------|
| `main.py` | Entry point — runs full pipeline |
| `src/config.py` | Central configuration (paths, seeds, constants) |
| `src/eda.py` | Exploratory data analysis and visualization |
| `src/preprocessing.py` | Data preparation, encoding, splitting, pipelines |
| `src/train.py` | Model training, evaluation, comparison (default params) |
| `src/optimize.py` | Cross-validation + GridSearchCV + before/after comparison |
| `outputs/model_results.csv` | Default metrics table |
| `outputs/cv_results.csv` | Cross-validation scores |
| `outputs/model_comparison.csv` | Default vs Tuned comparison |
| `outputs/model_comparison.png` | Before/After bar chart |
| `outputs/confusion_matrix.png` | Best model confusion matrix |
| `outputs/class_distribution.png` | Target class distribution chart |
| `outputs/correlation_matrix.png` | Feature correlation heatmap |
| `report/vize_raporu.md` | Final report document |

---

## Status Legend

| Symbol | Meaning |
|--------|---------|
| `[ ]` | Not started |
| `[/]` | In progress |
| `[x]` | Completed |
