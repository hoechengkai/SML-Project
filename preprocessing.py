"""Shared, model-independent utilities for the SML group project."""

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


SEED = 22
PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_PATH = PROJECT_ROOT / "data" / "training_data_ht2026.csv"
TARGET_COLUMN = "increase_stock"
TARGET_LABELS = ("low_bike_demand", "high_bike_demand")


def load_data(dataset_path: Path | str = DATASET_PATH) -> Tuple[pd.DataFrame, pd.Series]:
    """Load CSV relative to this module by default; return features and labels."""
    path = Path(dataset_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    data = pd.read_csv(path)
    if TARGET_COLUMN not in data.columns:
        raise KeyError(f"Missing target column {TARGET_COLUMN!r}; columns: {list(data.columns)}")
    check_data(data)
    return data.drop(columns=TARGET_COLUMN), data[TARGET_COLUMN].copy()


def check_data(data: pd.DataFrame) -> None:
    """Print schema and missingness, raise if target labels are missing or unexpected."""
    print("Data types:\n", data.dtypes)
    print("Missing values:\n", data.isna().sum())
    if TARGET_COLUMN not in data.columns:
        raise KeyError(f"Missing target column {TARGET_COLUMN!r}")
    observed = set(data[TARGET_COLUMN].dropna().unique())
    unexpected = observed - set(TARGET_LABELS)
    if unexpected:
        raise ValueError(f"Unexpected target labels: {sorted(unexpected)}")
    if data[TARGET_COLUMN].isna().any():
        raise ValueError(f"Target column {TARGET_COLUMN!r} contains missing values")


def get_feature_columns(features: pd.DataFrame) -> Tuple[list[str], list[str]]:
    """Return numeric and categorical feature names based on observed dtypes."""
    numeric = features.select_dtypes(include=[np.number]).columns.tolist()
    categorical = features.select_dtypes(exclude=[np.number]).columns.tolist()
    return numeric, categorical


def split_data(features: pd.DataFrame, target: pd.Series):
    """Create the shared stratified 80/20 training/validation split."""
    return train_test_split(features, target, test_size=0.20, random_state=SEED, stratify=target)


def make_preprocessor(numeric_features: list[str], categorical_features: list[str]) -> ColumnTransformer:
    """Build train-fold-fitted imputing, scaling and one-hot preprocessing."""
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features),
    ])


def make_cv() -> StratifiedKFold:
    """Return the shared shuffled stratified five-fold CV splitter."""
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def evaluate(y_true, y_pred) -> Dict[str, float]:
    """Calculate shared metrics, treating high bike demand as the positive class."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, pos_label="high_bike_demand", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label="high_bike_demand", zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, pos_label="high_bike_demand", zero_division=0)),
    }
