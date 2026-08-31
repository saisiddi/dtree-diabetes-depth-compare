"""Streamlit UI for the Decision Tree depth comparison.

Features:
  * Toggle between Model A (unrestricted) and Model B (max_depth=3).
  * Show the selected model's metrics, confusion matrix and feature importance,
    with a side-by-side A-vs-B comparison table.
  * Manual input form (sliders bounded by each feature's real min/max) for a
    live prediction from the selected model.

All displayed metrics come from metrics.json (produced by evaluate.py) so the
UI never invents numbers. Run:  streamlit run app.py
"""
from __future__ import annotations

import json
import os

import joblib
import pandas as pd
import streamlit as st

from data_utils import COLUMNS, load_raw, mark_missing
from train import MODEL_A_PATH, MODEL_B_PATH

HERE = os.path.dirname(__file__)
METRICS_PATH = os.path.join(HERE, "metrics.json")

FEATURES = [c for c in COLUMNS if c != "Outcome"]

# Integer-valued features get integer sliders.
INT_FEATURES = {"Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
                "Insulin", "Age"}


@st.cache_data
def load_metrics() -> dict:
    with open(METRICS_PATH) as f:
        return json.load(f)


@st.cache_data
def feature_bounds() -> dict:
    """Real min/max/median per feature, computed from the dataset with
    zero-as-missing values removed (so bounds are biologically sensible)."""
    df, _ = load_raw()
    marked = mark_missing(df)
    bounds = {}
    for feat in FEATURES:
        col = marked[feat].dropna()
        bounds[feat] = {
            "min": float(col.min()),
            "max": float(col.max()),
            "median": float(col.median()),
        }
    return bounds


@st.cache_resource
def load_models():
    return joblib.load(MODEL_A_PATH), joblib.load(MODEL_B_PATH)


def metric_rows(m: dict) -> pd.DataFrame:
    a, b = m["model_a"], m["model_b"]
    data = {
        "Model A (unrestricted)": [
            a["accuracy"], a["precision"], a["recall"], a["f1"],
            a["train_accuracy"], a["train_test_gap"], a["depth"], a["n_leaves"],
        ],
        "Model B (max_depth=3)": [
            b["accuracy"], b["precision"], b["recall"], b["f1"],
            b["train_accuracy"], b["train_test_gap"], b["depth"], b["n_leaves"],
        ],
    }
    idx = ["Test Accuracy", "Precision", "Recall", "F1-score",
           "Train Accuracy", "Train-Test Gap", "Tree Depth", "Leaves"]
    return pd.DataFrame(data, index=idx)


def confusion_df(cm) -> pd.DataFrame:
    return pd.DataFrame(
        cm,
        index=["Actual: No (0)", "Actual: Yes (1)"],
        columns=["Pred: No (0)", "Pred: Yes (1)"],
    )


def importance_df(fi: dict) -> pd.DataFrame:
    s = pd.Series(fi).sort_values(ascending=False)
    return s.to_frame("Importance")


def main():
    st.set_page_config(page_title="Decision Tree Diabetes — Depth Compare",
                       layout="wide")
    st.title("Decision Tree Diabetes Classifier — Depth Comparison")
    st.write(
        "Compare an unrestricted Decision Tree (Model A) against one capped at "
        "`max_depth=3` (Model B) on the Pima Indians Diabetes dataset."
    )

    metrics = load_metrics()
    bounds = feature_bounds()
    model_a, model_b = load_models()

    st.caption(f"Data source: {metrics.get('source', 'unknown')}")

    # --- Model toggle ---
    choice = st.radio(
        "Select model to inspect / predict with:",
        ["Model A (unrestricted)", "Model B (max_depth=3)"],
        horizontal=True,
    )
    is_a = choice.startswith("Model A")
    key = "model_a" if is_a else "model_b"
    model = model_a if is_a else model_b
    m = metrics[key]

    # --- Metrics side by side ---
    st.header("Metrics comparison (test set)")
    st.dataframe(metric_rows(metrics), width='stretch')
    st.info(
        f"Overfitting view — train-test accuracy gap: "
        f"Model A = {metrics['model_a']['train_test_gap']:.4f}, "
        f"Model B = {metrics['model_b']['train_test_gap']:.4f}. "
        "A smaller gap means less overfitting."
    )

    col1, col2 = st.columns(2)
    with col1:
        st.subheader(f"Confusion matrix — {choice}")
        st.dataframe(confusion_df(m["confusion_matrix"]), width='stretch')
    with col2:
        st.subheader(f"Feature importance — {choice}")
        st.bar_chart(importance_df(m["feature_importances"]))

    # Both feature-importance tables together.
    st.subheader("Feature importance — A vs B")
    fi_a = pd.Series(metrics["model_a"]["feature_importances"], name="Model A")
    fi_b = pd.Series(metrics["model_b"]["feature_importances"], name="Model B")
    fi_both = pd.concat([fi_a, fi_b], axis=1).sort_values("Model A", ascending=False)
    st.dataframe(fi_both, width='stretch')

    # --- Live prediction form ---
    st.header("Live prediction")
    st.write(
        f"Enter feature values (slider bounds = each feature's real min/max). "
        f"Prediction uses **{choice}**."
    )
    with st.form("predict"):
        inputs = {}
        cols = st.columns(2)
        for i, feat in enumerate(FEATURES):
            b = bounds[feat]
            with cols[i % 2]:
                if feat in INT_FEATURES:
                    inputs[feat] = st.slider(
                        feat, int(b["min"]), int(b["max"]), int(b["median"])
                    )
                else:
                    inputs[feat] = st.slider(
                        feat, float(b["min"]), float(b["max"]),
                        float(round(b["median"], 3)),
                    )
        submitted = st.form_submit_button("Predict")

    if submitted:
        X = pd.DataFrame([[inputs[f] for f in FEATURES]], columns=FEATURES)
        pred = int(model.predict(X)[0])
        proba = model.predict_proba(X)[0]
        label = "DIABETES (1)" if pred == 1 else "NO DIABETES (0)"
        st.subheader(f"Prediction: {label}")
        st.write(
            f"Probability — No diabetes: {proba[0]:.3f}, "
            f"Diabetes: {proba[1]:.3f}"
        )
        if pred == 1:
            st.error(f"{choice} predicts diabetes.")
        else:
            st.success(f"{choice} predicts no diabetes.")


if __name__ == "__main__":
    main()

