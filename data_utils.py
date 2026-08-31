"""Data loading and cleaning utilities for the Pima Indians Diabetes dataset.

Responsibilities:
  * Load the raw CSV (no header) either from a local copy or a public URL.
  * Assign the 9 canonical column names.
  * Audit and fix biologically-impossible zero values (zero-as-missing) for
    Glucose, BloodPressure, SkinThickness, Insulin and BMI via median
    imputation computed per Outcome class.

Decision Trees split on raw thresholds and are invariant to monotonic
transforms, so there is deliberately NO feature-scaling step here.
"""
from __future__ import annotations

import io
import os
import urllib.request

import numpy as np
import pandas as pd

COLUMNS = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
    "Outcome",
]

# Columns where a value of 0 is biologically impossible and therefore
# represents a missing reading rather than a real measurement.
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

DATA_URL = (
    "https://raw.githubusercontent.com/jbrownlee/Datasets/master/"
    "pima-indians-diabetes.data.csv"
)
LOCAL_CSV = os.path.join(os.path.dirname(__file__), "data", "pima-indians-diabetes.csv")


def _synthetic_fallback(n: int = 768, seed: int = 42) -> pd.DataFrame:
    """Generate a synthetic dataset matching the Pima schema.

    Only used when neither the local file nor the remote URL is reachable.
    The caller is responsible for flagging that synthetic data was used.
    """
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "Pregnancies": rng.integers(0, 15, n),
            "Glucose": rng.normal(120, 30, n).clip(40, 200).round(),
            "BloodPressure": rng.normal(69, 19, n).clip(30, 122).round(),
            "SkinThickness": rng.normal(20, 15, n).clip(0, 99).round(),
            "Insulin": rng.normal(80, 100, n).clip(0, 846).round(),
            "BMI": rng.normal(32, 7, n).clip(15, 67).round(1),
            "DiabetesPedigreeFunction": rng.uniform(0.08, 2.4, n).round(3),
            "Age": rng.integers(21, 81, n),
        }
    )
    # A crude but signal-bearing outcome so downstream models learn something.
    logit = (
        0.03 * (df["Glucose"] - 120)
        + 0.04 * (df["BMI"] - 32)
        + 0.02 * (df["Age"] - 33)
        + rng.normal(0, 1, n)
    )
    df["Outcome"] = (logit > 0.6).astype(int)
    return df


def load_raw() -> tuple[pd.DataFrame, str]:
    """Load the raw dataset and return (df, source_label).

    Priority: local CSV -> remote URL -> synthetic fallback.
    ``source_label`` is one of ``"local"``, ``"url"`` or ``"synthetic"``.
    """
    if os.path.exists(LOCAL_CSV):
        df = pd.read_csv(LOCAL_CSV, header=None)
        source = "local"
    else:
        try:
            with urllib.request.urlopen(DATA_URL, timeout=15) as resp:
                raw = resp.read().decode("utf-8")
            df = pd.read_csv(io.StringIO(raw), header=None)
            source = "url"
            # Cache locally for future runs.
            os.makedirs(os.path.dirname(LOCAL_CSV), exist_ok=True)
            df.to_csv(LOCAL_CSV, header=False, index=False)
        except Exception:  # noqa: BLE001 - any network failure -> fallback
            df = _synthetic_fallback()
            source = "synthetic"

    # Assign canonical column names (raw CSV has no header).
    if source != "synthetic":
        df.columns = COLUMNS
    return df, source


def audit_zeros(df: pd.DataFrame) -> pd.DataFrame:
    """Return a per-column audit of zero counts/percentages for the
    zero-as-missing columns."""
    rows = []
    n = len(df)
    for col in ZERO_AS_MISSING:
        zeros = int((df[col] == 0).sum())
        rows.append(
            {"column": col, "zeros": zeros, "pct": round(100.0 * zeros / n, 2)}
        )
    return pd.DataFrame(rows)


def mark_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy where zero-as-missing values are replaced with NaN.

    This does NOT impute — it only flags the impossible zeros so that
    imputation statistics can later be fit on the training split alone.
    """
    df = df.copy()
    for col in ZERO_AS_MISSING:
        df[col] = df[col].replace(0, np.nan)
    return df


def compute_medians(df: pd.DataFrame) -> dict[str, float]:
    """Compute the per-column median (ignoring NaN) for the zero-as-missing
    columns. Intended to be called on the TRAINING split only, to avoid
    leaking test-set information into the imputer.
    """
    return {col: float(df[col].median()) for col in ZERO_AS_MISSING}


def apply_medians(df: pd.DataFrame, medians: dict[str, float]) -> pd.DataFrame:
    """Fill NaN in the zero-as-missing columns using the supplied medians."""
    df = df.copy()
    for col in ZERO_AS_MISSING:
        df[col] = df[col].fillna(medians[col])
    return df


def fix_zeros(df: pd.DataFrame, medians: dict[str, float] | None = None) -> pd.DataFrame:
    """Replace zero-as-missing values with a plain per-column median.

    IMPORTANT — no class-conditional imputation. Earlier this module imputed
    each column with the median *within its Outcome class*. With ~49% of
    Insulin values missing, that filled value directly encoded the label,
    causing target leakage (Insulin dominated feature importance while the
    clinically strong Glucose/BMI predictors were suppressed). Using a plain
    column median avoids that leak.

    If ``medians`` is None they are computed from ``df`` itself (used for the
    standalone M2 audit); the training pipeline instead fits medians on the
    train split only via ``compute_medians`` + ``apply_medians``.
    """
    marked = mark_missing(df)
    if medians is None:
        medians = compute_medians(marked)
    return apply_medians(marked, medians)


def load_clean() -> tuple[pd.DataFrame, str]:
    """Convenience: load raw then apply the (self-fit) zero fix. Returns
    (clean_df, source). Note: this fits medians on the whole frame, so it is
    only for quick inspection — the model pipeline in train.py fits the
    imputer on the training split alone."""
    df, source = load_raw()
    clean = fix_zeros(df)
    return clean, source


if __name__ == "__main__":
    # M1 + M2 self-test / demonstration.
    df, source = load_raw()
    print(f"[M1] source={source}")
    print("[M1] df.head():")
    print(df.head())
    print(f"[M1] df.shape = {df.shape}")

    print("\n[M2] Zero audit BEFORE fix:")
    print(audit_zeros(df).to_string(index=False))

    clean = fix_zeros(df)
    print("\n[M2] Zero audit AFTER fix:")
    print(audit_zeros(clean).to_string(index=False))
