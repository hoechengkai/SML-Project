# Statistical Machine Learning Group Project

## Project overview

This project studies a binary classification task for Capital Bikeshare in Washington, DC: given the hour, calendar and weather observations, predict whether the District Department of Transportation should increase available bikes. The target is `increase_stock`, with `low_bike_demand` meaning no increase is needed and `high_bike_demand` meaning an increase is needed. The supplied training dataset has 1,600 observations; a separate test dataset is expected later.

The current shared foundation provides exploratory data analysis, consistent preprocessing, and naive benchmarks. Analysis, baseline and K-nearest neighbors work live in the existing notebooks (the KNN notebook is implemented end-to-end and saves `results/knn_results.json`); the standalone shared module provides preprocessing only.

## Dataset

The current CSV is `data/training_data_ht2026.csv`. It contains hour, weekday, month, holiday, weekday/weekend and summertime indicators, plus temperature, dew point, humidity, precipitation, snow, snow depth, wind speed, cloud cover and visibility. The dataset does not include an explicit date/week field, so week-level analysis is skipped unless such a field is added to a later dataset.

## Repository structure

```text
data/training_data_ht2026.csv
preprocessing.py                 # Shared loading, split and preprocessing
notebooks/data_analysis.ipynb    # EDA tables and plots
notebooks/naive_baseline.ipynb   # Naive validation benchmarks
notebooks/                       # Group method notebooks
plots/                           # Generated figures (created by analysis)
results/                         # Generated CSV/JSON summaries
requirements.txt
README.md
```

## Setup

Run commands from the project root. Python 3.10 or later is recommended.

> **Note:** the pinned versions in `requirements.txt` target Python 3.10–3.13. On Python 3.15+ they may have no prebuilt wheels (pip will try to compile them); install newer releases instead, e.g. `python -m pip install -U numpy pandas scikit-learn matplotlib jupyter`.

### macOS/Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Windows PowerShell

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run the analysis and baselines

```bash
python -m jupyter notebook
```

Open `notebooks/data_analysis.ipynb` or `notebooks/naive_baseline.ipynb` in the Jupyter browser, then run cells from top to bottom. The analysis notebook displays plots and saves figures as PNG files under `plots/`; descriptive statistics, target counts/proportions and numeric correlations are saved under `results/`. It handles the source column name `snowdepth`. The baseline notebook displays validation metrics and confusion matrices and writes them to `results/naive_baseline.json`.

## Shared preprocessing API

```python
from preprocessing import (
    load_data, split_data, get_feature_columns, make_preprocessor,
    make_cv, evaluate,
)

X, y = load_data()  # high demand = 1, low demand = 0
X_train, X_valid, y_train, y_valid = split_data(X, y)
numeric, categorical = get_feature_columns(X_train)
preprocess = make_preprocessor(numeric, categorical)
```

Place `preprocess` and the selected estimator together in a scikit-learn `Pipeline`. Fit that pipeline only on the training data (or inside each cross-validation fold); its imputers, scaler and encoder will then learn solely from those training rows. `make_cv()` provides the existing shared shuffled five-fold stratified splitter. `evaluate()` reports accuracy, precision, recall and F1, using high demand as the positive class.

Hour, day of week and month are treated as categorical and one-hot encoded. Missing numeric values are median-imputed and missing categorical values are most-frequent-imputed. Numerical features are standardized by default; use `scale_numeric=False` for tree-based estimators. Binary indicators remain numeric 0/1. No observations or outliers are removed automatically.

`split_data()` makes the agreed 80/20 stratified split with `random_state=22`. Target labels are encoded as `low_bike_demand = 0` and `high_bike_demand = 1`. The shared five-fold CV splitter also uses seed `22`.

## Naive benchmarks

The baseline notebook evaluates three simple classifiers on the same held-out validation set:

1. A majority-class prediction learned from the training partition.
2. Always predict high bike demand.
3. Always predict low bike demand.

Each reports accuracy, positive-class precision, recall, F1 and a confusion matrix in low/high label order. Keep these results as the minimum reference when comparing each group's later method; use the same split and metric definitions.

## Reproducibility and group workflow

The validation split, CV shuffle and target mapping are explicit and shared in `preprocessing.py`. All learned preprocessing belongs inside each model pipeline to prevent leakage across the validation split or CV folds. Coordinate modifications to shared preprocessing with the group. Keep the later test dataset untouched until final evaluation, and record method-specific assumptions and findings in the group's analysis materials.
