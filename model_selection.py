"""Model comparison on the shared validation split, and test-set evaluation.

Reproduces the comparison table in the report (Appendix, "Validation
Results", Table "tab:comparison") using the shared preprocessing module.
Run from the project root:

    python model_selection.py

The test-set part is inactive until the test data is released (it contains
no label column, so it is read with pandas directly, not with load_data).
"""
import json
from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from preprocessing import (SEED, load_data, split_data, get_feature_columns,
                           make_preprocessor, make_cv, evaluate, confusion)

ROOT = Path(__file__).resolve().parent
OUT_PATH = ROOT / "results" / "model_selection.json"

X, y = load_data()                                # encoding: low=0, high=1
X_train, X_valid, y_train, y_valid = split_data(X, y)   # shared 80/20 split
numeric, categorical = get_feature_columns(X_train)
cv = make_cv()                                     # shared 5-fold CV

# Tuned configurations as reported in the report (Appendix tables).
# The random forest is trained without feature scaling (as stated in the
# report); logistic regression and KNN use the shared scaled preprocessor.
models = {
    "Naive baseline": DummyClassifier(strategy="most_frequent"),
    "Random Forest": Pipeline([
        ("preprocess", make_preprocessor(numeric, categorical, scale_numeric=False)),
        ("model", RandomForestClassifier(n_estimators=300, max_depth=None,
                                         min_samples_leaf=1, random_state=SEED,
                                         n_jobs=-1)),
    ]),
    "Logistic Regression": Pipeline([
        ("preprocess", make_preprocessor(numeric, categorical)),
        ("model", LogisticRegression(C=1, class_weight="balanced",
                                     max_iter=2000, random_state=SEED)),
    ]),
    "KNN": Pipeline([
        ("preprocess", make_preprocessor(numeric, categorical)),
        ("model", KNeighborsClassifier(n_neighbors=3, weights="uniform",
                                      metric="manhattan")),
    ]),
}

comparison = {}
for name, model in models.items():
    model.fit(X_train, y_train)                    # fit on training rows only
    y_pred = model.predict(X_valid)
    comparison[name] = evaluate(y_valid, y_pred)
    print(f"{name}")
    print("  metrics:", comparison[name])
    print("  confusion (rows=true, cols=predicted; low, high):",
          confusion(y_valid, y_pred).tolist())

table = pd.DataFrame(comparison).T[["accuracy", "precision", "recall", "f1"]]
print("\n--- validation comparison table ---")
print(table.round(3).to_string())

# Expected values from the report (Appendix, Table "tab:comparison")
expected = {
    "Naive baseline": (0.819, 0.000),
    "Random Forest": (0.909, 0.701),
    "Logistic Regression": (0.853, 0.693),
    "KNN": (0.853, 0.484),
}
print("\n--- accuracy check vs report (accuracy, F1) ---")
all_ok = True
for name, (exp_acc, exp_f1) in expected.items():
    acc = comparison[name]["accuracy"]
    f1 = comparison[name]["f1"]
    ok = abs(acc - exp_acc) <= 0.001 and abs(f1 - exp_f1) <= 0.001
    all_ok &= ok
    print(f"[{'OK' if ok else 'DIFF'}] {name}: report acc={exp_acc:.3f} f1={exp_f1:.3f} | "
          f"actual acc={acc:.3f} f1={f1:.3f}")
print("\nRESULT:", "ALL NUMBERS MATCH THE REPORT" if all_ok
                  else "DISCREPANCY - update the report tables before submitting")

OUT_PATH.parent.mkdir(exist_ok=True)
OUT_PATH.write_text(json.dumps({
    "seed": SEED,
    "validation_split": f"{len(X_train)}/{len(X_valid)}",
    "comparison": comparison,
}, indent=2) + "\n", encoding="utf-8")
print("Saved:", OUT_PATH)

# --- Final (test-set) evaluation: activate when the test CSV is released ---
# X_test = pd.read_csv(ROOT / "data" / "test_data_ht2026.csv")   # no labels
# production = models["Random Forest"]                     # fit on train + validation
# production.fit(pd.concat([X_train, X_valid]), pd.concat([y_train, y_valid]))
# y_test_pred = pd.Series(production.predict(X_test), name="increase_stock")
# y_test_pred.to_csv(ROOT / "results" / "test_predictions.csv", index=False)