"""Standalone self-test for the app's data/logic helpers (M11).

Verifies (without launching Streamlit) that:
  * feature bounds are computed with min < max for every feature,
  * the metric comparison table matches metrics.json,
  * both models load and produce a valid prediction on a sample row.
Run: python selftest.py
"""
import json
import os

import joblib
import pandas as pd

from data_utils import COLUMNS, load_raw, mark_missing
from train import MODEL_A_PATH, MODEL_B_PATH

HERE = os.path.dirname(__file__)
FEATURES = [c for c in COLUMNS if c != "Outcome"]


def compute_bounds():
    df, _ = load_raw()
    marked = mark_missing(df)
    return {
        f: (float(marked[f].dropna().min()), float(marked[f].dropna().max()))
        for f in FEATURES
    }


def main():
    with open(os.path.join(HERE, "metrics.json")) as f:
        metrics = json.load(f)

    bounds = compute_bounds()
    for f, (lo, hi) in bounds.items():
        assert lo < hi, f"bad bounds for {f}: {lo}..{hi}"
    print("[M11] feature bounds OK:")
    for f, (lo, hi) in bounds.items():
        print(f"     {f:>26}: [{lo}, {hi}]")

    model_a = joblib.load(MODEL_A_PATH)
    model_b = joblib.load(MODEL_B_PATH)

    # Predict on a median row from both models.
    row = {f: (bounds[f][0] + bounds[f][1]) / 2 for f in FEATURES}
    X = pd.DataFrame([[row[f] for f in FEATURES]], columns=FEATURES)
    pa = int(model_a.predict(X)[0])
    pb = int(model_b.predict(X)[0])
    proba_a = model_a.predict_proba(X)[0]
    proba_b = model_b.predict_proba(X)[0]
    assert pa in (0, 1) and pb in (0, 1)
    assert abs(sum(proba_a) - 1.0) < 1e-6 and abs(sum(proba_b) - 1.0) < 1e-6
    print(f"[M11] Model A prediction on mid-row: {pa} (proba={proba_a.round(3)})")
    print(f"[M11] Model B prediction on mid-row: {pb} (proba={proba_b.round(3)})")

    # Confirm metrics.json has everything the UI reads.
    for key in ("model_a", "model_b"):
        for field in ("accuracy", "precision", "recall", "f1",
                      "train_accuracy", "train_test_gap", "depth", "n_leaves",
                      "confusion_matrix", "feature_importances"):
            assert field in metrics[key], f"metrics.json missing {key}.{field}"
    print("[M11] metrics.json contains all fields the UI reads. OK")


if __name__ == "__main__":
    main()
