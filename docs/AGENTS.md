# AGENTS.md

## Must-follow constraints

- All code, comments, docstrings, variable names, log messages, and output text must be in **English**.
- All generated output files (CSV, PNG, text) must use English labels and headers.
- Code is licensed under **MIT**. The dataset (`data/maternal_health_risk.csv`) is licensed under **CC BY 4.0** by its original provider. Never mix these; never claim the dataset is MIT-licensed.
- Do not add Jupyter notebooks (`.ipynb`) to this repository. All code lives in `.py` files.
- Do not install or import libraries not listed in `requirements.txt` without updating the file first.

## Repo-specific conventions

- Entry point: `python main.py` runs the full pipeline (EDA → Preprocessing → Training → Evaluation).
- All constants (paths, seeds, split ratios, model params) live in `src/config.py`. No magic numbers in other modules.
- All generated artifacts (plots, CSVs) are saved to `outputs/`. Never write outputs to `src/`, `data/`, or project root.
- Virtual environment directory is `.venv`. Activate with `source .venv/bin/activate`.
- `src/` is a Python package. Import modules via `from src.<module> import <function>`.

## Important locations

- `src/config.py` — Central configuration (paths, random seed, test split ratio)
- `data/maternal_health_risk.csv` — UCI Maternal Health Risk dataset (do not modify)
- `outputs/` — All generated plots and result files
- `docs/PROGRESS.md` — Task tracker, update checkboxes as work completes

## Change safety rules

- Never modify or overwrite `data/maternal_health_risk.csv`.
- When adding a new dependency, pin a minimum version in `requirements.txt`.
- Keep `main.py` thin — logic belongs in `src/` modules, not in the entry point.

## Known gotchas

- Python on this machine is 3.9.6 (macOS system Python). Avoid syntax or features exclusive to 3.10+ (e.g., `match/case`, `X | Y` union types).
- The dataset target column `RiskLevel` contains string labels. Encode before training.
- Some models (LR, KNN, SVM) require feature scaling; others (DT, RF) do not. Use `sklearn.pipeline.Pipeline` to prevent data leakage.
