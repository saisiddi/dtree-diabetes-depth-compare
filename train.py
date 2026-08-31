"""Train the two Decision Tree models and persist them.

Pipeline:
  M3  split the cleaned DataFrame 80/20 (random_state=42)
  M4  define X (all cols except Outcome) and y (Outcome)
  M5  Model A: DecisionTreeClassifier(random_state=42)  -- unrestricted
  M7  Model B: DecisionTreeClassifier(max_depth=3, random_state=42)

Artifacts produced: model_a.pkl, model_b.pkl, train_info.json.
No scaling step: Decision Trees are invariant to monotonic feature transforms.
"""
from __future__ import annotations

import json
import os

import joblib
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from data_utils import apply_medians, compute_medians, load_raw, mark_missing

HERE = os.path.dirname(__file__)
RANDOM_STATE = 42
TARGET = "Outcome"

MODEL_A_PATH = os.path.join(HERE, "model_a.pkl")
MODEL_B_PATH = os.path.join(HERE, "model_b.pkl")
TRAIN_INFO_PATH = os.path.join(HERE, "train_info.json")


def get_split():
    """Load data and return (X_train, X_test, y_train, y_test, source).

    Zero-as-missing values are flagged as NaN, the data is split 80/20
    (stratified, random_state=42), and imputation medians are fit on the
    TRAINING split only and then applied to both splits. This keeps the test
    set fully out of the imputer and avoids leakage. This function is the
    single source of truth for the split so train.py and evaluate.py always
    operate on identical partitions.

    Returns a 6-tuple: (X_train, X_test, y_train, y_test, source, medians)
    where ``medians`` is the train-fit imputation dict.
    """
    df, source = load_raw()
    marked = mark_missing(df)  # zeros -> NaN, not yet imputed
    X = marked.drop(columns=[TARGET])
    y = marked[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    medians = compute_medians(X_train)  # fit on train only
    X_train = apply_medians(X_train, medians)
    X_test = apply_medians(X_test, medians)
    return X_train, X_test, y_train, y_test, source, medians


def build_models():
    """Model A (unrestricted) and Model B (max_depth=3)."""
    model_a = DecisionTreeClassifier(random_state=RANDOM_STATE)
    model_b = DecisionTreeClassifier(max_depth=3, random_state=RANDOM_STATE)
    return model_a, model_b


def main():
    X_train, X_test, y_train, y_test, source, fitted_medians = get_split()

    # M3 report
    print(f"[M3] source={source}")
    print(f"[M3] train rows = {len(X_train)}, test rows = {len(X_test)}")
    print(f"[M3] total = {len(X_train) + len(X_test)}")

    # M4 report
    print(f"\n[M4] X.columns = {X_train.columns.tolist()}")
    print("[M4] class balance (train):")
    print(y_train.value_counts(normalize=True).round(4).to_string())
    print("[M4] class balance (test):")
    print(y_test.value_counts(normalize=True).round(4).to_string())

    model_a, model_b = build_models()

    # M5 Model A
    model_a.fit(X_train, y_train)
    a_train_acc = accuracy_score(y_train, model_a.predict(X_train))
    a_test_acc = accuracy_score(y_test, model_a.predict(X_test))
    print(f"\n[M5] Model A (unrestricted) depth={model_a.get_depth()} "
          f"leaves={model_a.get_n_leaves()}")
    print(f"[M5] Model A train_acc={a_train_acc:.4f} test_acc={a_test_acc:.4f} "
          f"gap={a_train_acc - a_test_acc:.4f}")

    # M7 Model B
    model_b.fit(X_train, y_train)
    b_train_acc = accuracy_score(y_train, model_b.predict(X_train))
    b_test_acc = accuracy_score(y_test, model_b.predict(X_test))
    print(f"\n[M7] Model B (max_depth=3) depth={model_b.get_depth()} "
          f"leaves={model_b.get_n_leaves()}")
    print(f"[M7] Model B train_acc={b_train_acc:.4f} test_acc={b_test_acc:.4f} "
          f"gap={b_train_acc - b_test_acc:.4f}")

    joblib.dump(model_a, MODEL_A_PATH)
    joblib.dump(model_b, MODEL_B_PATH)

    train_info = {
        "source": source,
        "random_state": RANDOM_STATE,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "features": X_train.columns.tolist(),
        "impute_medians": {k: round(float(v), 4) for k, v in fitted_medians.items()},
        "model_a": {
            "params": model_a.get_params(),
            "depth": int(model_a.get_depth()),
            "n_leaves": int(model_a.get_n_leaves()),
            "train_acc": round(float(a_train_acc), 4),
            "test_acc": round(float(a_test_acc), 4),
            "train_test_gap": round(float(a_train_acc - a_test_acc), 4),
        },
        "model_b": {
            "params": model_b.get_params(),
            "depth": int(model_b.get_depth()),
            "n_leaves": int(model_b.get_n_leaves()),
            "train_acc": round(float(b_train_acc), 4),
            "test_acc": round(float(b_test_acc), 4),
            "train_test_gap": round(float(b_train_acc - b_test_acc), 4),
        },
    }
    with open(TRAIN_INFO_PATH, "w") as f:
        json.dump(train_info, f, indent=2, default=str)
    print(f"\n[train] saved {MODEL_A_PATH}, {MODEL_B_PATH}, {TRAIN_INFO_PATH}")

    # Sanity check that the depth cap actually took effect and reduces overfit.
    assert model_b.get_depth() <= 3, "Model B depth cap not applied!"
    assert (a_train_acc - a_test_acc) > (b_train_acc - b_test_acc), (
        "Model B did not reduce the train-test gap vs Model A"
    )
    print("[train] sanity checks passed (depth cap applied; B overfits less).")


if __name__ == "__main__":
    main()
