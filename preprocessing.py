from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 22
PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_PATH = PROJECT_ROOT / "data" / "training_data_ht2026.csv"
TARGET_COLUMN = "increase_stock"
TARGET_LABELS = ("low_bike_demand", "high_bike_demand")
TARGET_MAPPING = {"low_bike_demand": 0, "high_bike_demand": 1}

# These fields are discrete categories even when encoded as integers.
CATEGORICAL_FEATURES = ("hour_of_day", "day_of_week", "month")
BINARY_FEATURES = ("holiday", "weekday", "summertime")


def load_data(dataset_path: Path | str = DATASET_PATH) -> tuple[pd.DataFrame, pd.Series]:
    """Load a dataset and return predictors and consistently encoded target."""
    path = Path(dataset_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")
    data = pd.read_csv(path)
    check_data(data)
    return data.drop(columns=TARGET_COLUMN), data[TARGET_COLUMN].map(TARGET_MAPPING).astype(int)


def check_data(data: pd.DataFrame) -> None:
    """Validate required target labels and report schema and missing values."""
    if TARGET_COLUMN not in data.columns:
        raise KeyError(f"Missing target column {TARGET_COLUMN!r}")
    if data[TARGET_COLUMN].isna().any():
        raise ValueError(f"Target column {TARGET_COLUMN!r} contains missing values")
    unexpected = set(data[TARGET_COLUMN].unique()) - set(TARGET_LABELS)
    if unexpected:
        raise ValueError(f"Unexpected target labels: {sorted(unexpected)}")
    print("Data types:\n", data.dtypes)
    print("Missing values:\n", data.isna().sum())


def get_feature_columns(features: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Return continuous numeric and categorical predictor names."""
    categorical = [c for c in CATEGORICAL_FEATURES if c in features]
    categorical += [c for c in features.select_dtypes(exclude=[np.number]).columns
                    if c not in categorical]
    numeric = [c for c in features.select_dtypes(include=[np.number]).columns
               if c not in categorical]
    return numeric, categorical


def split_data(features: pd.DataFrame, target: pd.Series):
    """Create the shared stratified 80/20 train-validation split (seed 22)."""
    return train_test_split(features, target, test_size=0.20,
                            random_state=SEED, stratify=target)


def make_preprocessor(numeric_features: list[str], categorical_features: list[str],
                      *, scale_numeric: bool = True) -> ColumnTransformer:
    """Build imputing, one-hot encoding and scaling fitted on training rows.

    Calendar categoricals use one-hot encoding. Binary predictors stay numeric
    0/1. Set ``scale_numeric=False`` for models that do not need scaling.
    """
    transformers = []
    if numeric_features:
        numeric_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
        if scale_numeric:
            numeric_steps.append(("scaler", StandardScaler()))
        transformers.append(("numeric", Pipeline(numeric_steps), numeric_features))
    if categorical_features:
        cat_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ])
        transformers.append(("categorical", cat_pipeline, categorical_features))
    return ColumnTransformer(transformers, remainder="drop")


def make_cv() -> StratifiedKFold:
    """Return the shared shuffled, stratified five-fold CV splitter."""
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def evaluate(y_true, y_pred) -> dict[str, float]:
    """Return binary classification metrics with high demand as positive."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
    }


def confusion(y_true, y_pred) -> np.ndarray:
    """Return confusion matrix in [low, high] label order."""
    return confusion_matrix(y_true, y_pred, labels=[0, 1])
