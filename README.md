# Statistical Machine Learning Group Project

This project studies a binary classification task: predicting whether Washington, DC bike stock needs to be increased (`high_bike_demand`) or not (`low_bike_demand`). The supplied training data contains 1,600 observations. A separate test set is expected later. Analysis and model work are intentionally left for the group.

## Project structure

```text
data/training_data_ht2026.csv
notebooks/data_analysis.ipynb
notebooks/naive_baseline.ipynb
notebooks/logistic_regression.ipynb
notebooks/knn.ipynb
notebooks/random_forest.ipynb
preprocessing.py
requirements.txt
README.md
.gitignore
```

## Setup

Run these commands from the project root.

### Windows (PowerShell)

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m jupyter notebook
```

### macOS/Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyter notebook
```

Open notebooks from the `notebooks/` directory. They add the project root to the import path and use the shared functions in `preprocessing.py`; the CSV path is resolved relative to that Python module. `load_data()` returns feature and target data. The shared seed is `SEED = 22`; `split_data()`, `make_preprocessor()`, `make_cv()`, and `evaluate()` provide common starting utilities. Place learned preprocessing inside estimator pipelines so it is fitted separately within each training fold.

## Group workflow

Coordinate notebook ownership and agree on any changes to shared preprocessing before comparing results. Keep the validation split consistent across methods. Tune hyperparameters using cross-validation, but do not report the best tuning score as an unbiased generalisation estimate. Consider nested cross-validation or another justified independent evaluation procedure for fair comparison. Keep the later test set untouched until final evaluation of the selected model. Record decisions, limitations, and results in the relevant notebook; do not infer findings from unanalysed data.
