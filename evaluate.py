"""Evaluate both Decision Tree models and produce the comparison artifacts.

Produces:
  * Per-model metrics: accuracy, precision, recall, F1, confusion matrix (M6/M8)
  * A side-by-side A-vs-B comparison table incl. train-test gap (M9)
  * confusion_matrix.png (both models, side by side)
  * metrics.json (single source of truth consumed by the Streamlit UI)
"""
from __future__ import annotations

import json
import os

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from train import (
    MODEL_A_PATH,
    MODEL_B_PATH,
    TRAIN_INFO_PATH,
    get_split,
)

HERE = os.path.dirname(__file__)
METRICS_PATH = os.path.join(HERE, "metrics.json")
CM_PNG = os.path.join(HERE, "confusion_matrix.png")


def evaluate_model(model, X_train, y_train, X_test, y_test) -> dict:
    """Compute the 5 required metrics (+ train/test accuracy & gap) for one model."""
    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)

    train_acc = accuracy_score(y_train, train_pred)
    test_acc = accuracy_score(y_test, test_pred)
    cm = confusion_matrix(y_test, test_pred)

    return {
        "accuracy": round(float(test_acc), 4),
        "precision": round(float(precision_score(y_test, test_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, test_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, test_pred, zero_division=0)), 4),
        "train_accuracy": round(float(train_acc), 4),
        "test_accuracy": round(float(test_acc), 4),
        "train_test_gap": round(float(train_acc - test_acc), 4),
        "confusion_matrix": cm.tolist(),
        "depth": int(model.get_depth()),
        "n_leaves": int(model.get_n_leaves()),
        "feature_importances": {
            col: round(float(imp), 6)
            for col, imp in zip(X_train.columns, model.feature_importances_)
        },
    }


def plot_confusion_matrices(metrics: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key, title in (
        (axes[0], "model_a", "Model A (unrestricted)"),
        (axes[1], "model_b", "Model B (max_depth=3)"),
    ):
        cm = metrics[key]["confusion_matrix"]
        im = ax.imshow(cm, cmap="Blues")
        ax.set_title(f"{title}\nacc={metrics[key]['accuracy']:.3f}")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        for i in range(2):
            for j in range(2):
                ax.text(
                    j, i, str(cm[i][j]), ha="center", va="center",
                    color="white" if cm[i][j] > (max(max(cm)) / 2) else "black",
                )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(CM_PNG, dpi=120)
    plt.close(fig)


def comparison_table(metrics: dict) -> str:
    a, b = metrics["model_a"], metrics["model_b"]
    rows = [
        ("Metric", "Model A (unrestricted)", "Model B (max_depth=3)"),
        ("Test Accuracy", f"{a['accuracy']:.4f}", f"{b['accuracy']:.4f}"),
        ("Precision", f"{a['precision']:.4f}", f"{b['precision']:.4f}"),
        ("Recall", f"{a['recall']:.4f}", f"{b['recall']:.4f}"),
        ("F1-score", f"{a['f1']:.4f}", f"{b['f1']:.4f}"),
        ("Train Accuracy", f"{a['train_accuracy']:.4f}", f"{b['train_accuracy']:.4f}"),
        ("Train-Test Gap", f"{a['train_test_gap']:.4f}", f"{b['train_test_gap']:.4f}"),
        ("Tree Depth", str(a["depth"]), str(b["depth"])),
        ("Leaves", str(a["n_leaves"]), str(b["n_leaves"])),
    ]
    widths = [max(len(r[c]) for r in rows) for c in range(3)]
    lines = []
    for idx, r in enumerate(rows):
        line = " | ".join(r[c].ljust(widths[c]) for c in range(3))
        lines.append(line)
        if idx == 0:
            lines.append("-+-".join("-" * widths[c] for c in range(3)))
    return "\n".join(lines)


def main():
    X_train, X_test, y_train, y_test, source, _ = get_split()
    model_a = joblib.load(MODEL_A_PATH)
    model_b = joblib.load(MODEL_B_PATH)

    metrics = {
        "source": source,
        "model_a": evaluate_model(model_a, X_train, y_train, X_test, y_test),
        "model_b": evaluate_model(model_b, X_train, y_train, X_test, y_test),
        "labels": {"model_a": "Model A (unrestricted)", "model_b": "Model B (max_depth=3)"},
    }

    print("[M6] Model A metrics:")
    for k in ("accuracy", "precision", "recall", "f1"):
        print(f"     {k}: {metrics['model_a'][k]:.4f}")
    print(f"     confusion_matrix: {metrics['model_a']['confusion_matrix']}")

    print("\n[M8] Model B metrics:")
    for k in ("accuracy", "precision", "recall", "f1"):
        print(f"     {k}: {metrics['model_b'][k]:.4f}")
    print(f"     confusion_matrix: {metrics['model_b']['confusion_matrix']}")

    print("\n[M9] A-vs-B comparison:")
    print(comparison_table(metrics))

    plot_confusion_matrices(metrics)

    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\n[evaluate] saved {METRICS_PATH} and {CM_PNG}")

    # M9 sanity check: capping depth must reduce the train-test gap.
    gap_a = metrics["model_a"]["train_test_gap"]
    gap_b = metrics["model_b"]["train_test_gap"]
    assert gap_b < gap_a, (
        f"Expected Model B gap ({gap_b}) < Model A gap ({gap_a}); "
        "depth cap did not reduce overfitting."
    )
    print(f"[M9] sanity check passed: gap_B ({gap_b}) < gap_A ({gap_a}).")


if __name__ == "__main__":
    main()
