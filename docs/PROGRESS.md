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

## Phase 5: Analysis & Interpretation

- [ ] Write interpretation of results:
  - [ ] Which model performed best and why (1-2 sentences)
  - [ ] Which model performed worst and why
  - [ ] Tree-based vs. linear/distance-based comparison
  - [ ] Class-level performance observations (e.g., mid-risk confusion)
- [ ] Document limitations:
  - [ ] Small dataset (~1K samples)
  - [ ] Only classical ML (no deep learning)
  - [ ] No hyperparameter tuning (default params)
  - [ ] Limited generalizability

---

## Phase 6: Report Writing

- [ ] Draft report in `report/21290270.md`
  - [ ] Title: "Maternal Health Risk Classification Using Five Machine Learning Algorithms"
  - [ ] Section 1: Objective
  - [ ] Section 2: Dataset description
  - [ ] Section 3: Methodology (algorithms, preprocessing, pipeline)
  - [ ] Section 4: Evaluation metrics
  - [ ] Section 5: Results (table + confusion matrix + interpretation)
  - [ ] Section 6: Conclusion & Limitations
- [ ] Embed output images (confusion matrix, class distribution)
- [ ] Proofread and finalize

---

## Phase 7: Repository Finalization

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

## Phase 8: Optional Enhancements (Bonus)

- [ ] Hyperparameter tuning with `GridSearchCV` or `RandomizedSearchCV`
- [ ] Feature importance analysis (Random Forest / Decision Tree)
- [ ] SHAP values for model explainability
- [ ] ROC curves (one-vs-rest for multi-class)
- [ ] Cross-validation scores (`cross_val_score`)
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
| `src/train.py` | Model training, evaluation, comparison |
| `outputs/model_results.csv` | Final metrics table |
| `outputs/confusion_matrix.png` | Best model confusion matrix |
| `outputs/class_distribution.png` | Target class distribution chart |
| `outputs/correlation_matrix.png` | Feature correlation heatmap |
| `report/21290270.md` | Final report document |

---

## Status Legend

| Symbol | Meaning |
|--------|---------|
| `[ ]` | Not started |
| `[/]` | In progress |
| `[x]` | Completed |
