"""Feature-importance interpretation for both Decision Tree models.

Produces:
  * feature_importance_a.png / feature_importance_b.png (bar charts)
  * feature_importance.md  — a written comparison of which features each
    model relied on, sourced entirely from the trained models' real
    `.feature_importances_` arrays.
"""
from __future__ import annotations

import os

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from train import MODEL_A_PATH, MODEL_B_PATH, get_split

HERE = os.path.dirname(__file__)
FI_MD = os.path.join(HERE, "feature_importance.md")
FI_A_PNG = os.path.join(HERE, "feature_importance_a.png")
FI_B_PNG = os.path.join(HERE, "feature_importance_b.png")

TOP_EXPECTED = {"Glucose", "BMI"}


def importances(model, features):
    """Return a list of (feature, importance) sorted descending."""
    pairs = list(zip(features, (float(x) for x in model.feature_importances_)))
    return sorted(pairs, key=lambda p: p[1], reverse=True)


def plot_bar(pairs, title, path):
    feats = [p[0] for p in pairs]
    vals = [p[1] for p in pairs]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(feats[::-1], vals[::-1], color="#4C78A8")
    ax.set_title(title)
    ax.set_xlabel("Feature importance (Gini)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def md_table(pairs) -> str:
    lines = ["| Feature | Importance |", "|---|---|"]
    for feat, val in pairs:
        lines.append(f"| {feat} | {val:.4f} |")
    return "\n".join(lines)


def main():
    X_train, _, _, _, _, _ = get_split()
    features = X_train.columns.tolist()
    model_a = joblib.load(MODEL_A_PATH)
    model_b = joblib.load(MODEL_B_PATH)

    imp_a = importances(model_a, features)
    imp_b = importances(model_b, features)

    print("[M10] Model A feature importances (sorted):")
    for f, v in imp_a:
        print(f"     {f:>26}: {v:.4f}")
    print("\n[M10] Model B feature importances (sorted):")
    for f, v in imp_b:
        print(f"     {f:>26}: {v:.4f}")

    plot_bar(imp_a, "Model A (unrestricted) — feature importance", FI_A_PNG)
    plot_bar(imp_b, "Model B (max_depth=3) — feature importance", FI_B_PNG)

    top_a = {f for f, _ in imp_a[:3]}
    top_b = {f for f, _ in imp_b[:3]}

    md = f"""# Feature Importance — Model A vs Model B

Values are Gini-based `feature_importances_` read directly from the two
trained `DecisionTreeClassifier` models. They sum to 1.0 per model.

## Model A (unrestricted)

{md_table(imp_a)}

## Model B (max_depth=3)

{md_table(imp_b)}

## Comparison

- **Model A** distributes importance across many features because its deep tree
  ({model_a.get_depth()} levels, {model_a.get_n_leaves()} leaves) keeps splitting
  on secondary features to memorize the training set.
- **Model B** is forced to spend its {model_b.get_depth()} levels
  ({model_b.get_n_leaves()} leaves) on only the most discriminative features,
  so importance concentrates on the top predictors.
- Top-3 features — Model A: {sorted(top_a)}; Model B: {sorted(top_b)}.
- **Glucose** and **BMI** are well-documented strong predictors for the Pima
  dataset. Model A top-3 contains {sorted(top_a & TOP_EXPECTED)} of them;
  Model B top-3 contains {sorted(top_b & TOP_EXPECTED)} of them.

Model B's reliance on the clinically meaningful features (rather than noise
features that only help on the training set) is another view of why it
generalizes better than Model A.
"""
    with open(FI_MD, "w", encoding="utf-8") as f:
        f.write(md)
    print(f"\n[M10] wrote {FI_MD}, {FI_A_PNG}, {FI_B_PNG}")

    # Red-flag check: Glucose should rank highly in both models.
    assert imp_a[0][0] == "Glucose" or "Glucose" in top_a, (
        "Glucose not among Model A top features — pipeline red flag."
    )
    assert "Glucose" in top_b, (
        "Glucose not among Model B top features — pipeline red flag."
    )
    # At least one of Glucose/BMI should be a top predictor in each.
    assert top_a & TOP_EXPECTED, "Neither Glucose nor BMI top-ranked in Model A."
    assert top_b & TOP_EXPECTED, "Neither Glucose nor BMI top-ranked in Model B."
    print("[M10] sanity check passed: Glucose/BMI rank highly in both models.")


if __name__ == "__main__":
    main()
