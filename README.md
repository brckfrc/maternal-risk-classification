# Maternal Health Risk Classification

Comparing five classical machine learning algorithms for predicting maternal health risk levels using the UCI Maternal Health Risk dataset.

## About

This project performs multi-class classification on maternal health data to predict pregnancy risk levels (**low risk**, **mid risk**, **high risk**) based on clinical measurements collected from hospitals and clinics in Bangladesh through an IoT-based risk monitoring system.

Five algorithms are trained and compared:

| # | Algorithm | Type |
|---|-----------|------|
| 1 | Logistic Regression | Linear |
| 2 | K-Nearest Neighbors (KNN) | Distance-based |
| 3 | Support Vector Machine (SVM) | Kernel-based |
| 4 | Decision Tree | Tree-based |
| 5 | Random Forest | Ensemble (tree-based) |

## Dataset

| Property | Value |
|----------|-------|
| **Name** | Maternal Health Risk |
| **Source** | [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/863/maternal+health+risk) |
| **Instances** | 1,014 |
| **Features** | 6 (Age, SystolicBP, DiastolicBP, BS, BodyTemp, HeartRate) |
| **Target** | RiskLevel (low risk / mid risk / high risk) |
| **Missing Values** | None |
| **License** | CC BY 4.0 |

**Citation (as provided by UCI):**

> Ahmed, M. & Kashem, M. (2020). Maternal Health Risk [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5DP5D

## Project Structure

```
maternal-risk-classification/
├── main.py                  # Entry point — runs the full pipeline
├── requirements.txt         # Python dependencies
├── AGENTS.md                # Coding agent instructions
├── LICENSE                  # MIT (code only)
│
├── src/
│   ├── config.py            # Central configuration
│   ├── eda.py               # Exploratory data analysis
│   ├── preprocessing.py     # Data preparation & pipelines
│   └── train.py             # Model training & evaluation
│
├── data/
│   └── maternal_health_risk.csv   # UCI dataset (CC BY 4.0)
│
├── outputs/                 # Generated plots and results
│
├── docs/
│   └── PROGRESS.md          # Development progress tracker
│
└── report/                  # Final report
```

## Getting Started

### Prerequisites

- Python 3.9+

### Setup

```bash
# Clone the repository
git clone https://github.com/brckfrc/maternal-risk-classification.git
cd maternal-risk-classification

# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Run

```bash
python main.py
```

This executes the full pipeline:
1. **EDA** — Exploratory data analysis and visualizations
2. **Preprocessing** — Feature/target split, encoding, train-test split, pipeline construction
3. **Training & Evaluation** — Train 5 models, compute metrics, generate comparison table and confusion matrix

Results are saved to `outputs/`.

## Results

_Results will be added after model training is complete._

## License

- **Code** in this repository is licensed under the [MIT License](LICENSE).
- **Dataset** is **not** covered by the MIT license; the [Maternal Health Risk dataset](https://archive.ics.uci.edu/dataset/863/maternal+health+risk) is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) by its original provider. See the [citation](#dataset) above for proper attribution.
