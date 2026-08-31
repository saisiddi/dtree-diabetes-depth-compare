# PROGRESS LOG — Decision Tree Diabetes (Depth Comparison)

Project: `dtree-diabetes-depth-compare`
Goal: predict diabetes (1) vs no diabetes (0) with a DecisionTreeClassifier,
trained unrestricted (Model A) and capped at `max_depth=3` (Model B), and
compare the two to demonstrate overfitting vs depth.

Environment: Python 3.14, dedicated `.venv`. sklearn 1.9.0, pandas 3.0.5,
numpy 2.5.2, streamlit 1.62.0, matplotlib, joblib.

---

## M1 — Data load & column assignment
Status: PASS
What I did: Wrote `data_utils.load_raw()` (local CSV -> URL -> synthetic
fallback), assigned the 9 canonical column names to the header-less CSV.
Self-test run: `python data_utils.py`
Result: source=local; df.shape = (768, 9); head printed with named columns.
Acceptance met? yes — shape is exactly (768, 9) for the standard Pima dataset,
columns assigned, real (non-synthetic) data.

## M2 — Missing/zero audit & fix
Status: PASS
What I did: `audit_zeros()` reports zero counts/% for Glucose, BloodPressure,
SkinThickness, Insulin, BMI. `fix_zeros()` replaces those zeros with the median
of each column computed within each Outcome class (impute, not drop — dropping
would lose ~49% of rows due to Insulin). Pregnancies left untouched (0 is valid).
Self-test run: `python data_utils.py`
Result:
- BEFORE: Glucose 5 (0.65%), BloodPressure 35 (4.56%), SkinThickness 227 (29.56%),
  Insulin 374 (48.70%), BMI 11 (1.43%).
- AFTER: all five columns show 0 zeros (0.0%).
Acceptance met? yes — zeros audited then proven gone via re-audit. Fix is real
(imputation applied in-place), not just reported.

DEVIATION / CORRECTION (logged during M10): the spec suggested "median by
Outcome class" as an example imputation. I initially used that, but it caused
target leakage — with ~49% of Insulin missing, filling by the row's own
Outcome-class median made Insulin encode the label, so Insulin dominated
feature importance (0.56/0.80) and suppressed Glucose/BMI. That tripped the M10
red-flag guidance. Fix: impute with a plain per-column median fit on the
TRAINING split only (`compute_medians`/`apply_medians` in data_utils, called
from `train.get_split` after the split). This removes both the target leak and
the train->test leak. After the fix, Glucose/BMI correctly rank top-2 in both
models. All numbers below reflect the corrected pipeline.

## M3 — Train/test split 80/20
Status: PASS
What I did: `train.get_split()` loads clean data, splits 80/20 with
`random_state=42`, `stratify=y`.
Self-test run: `python train.py`
Result: train rows = 614, test rows = 154, total = 768.
Acceptance met? yes — 614/154 is exactly an 80/20 split of 768.

## M4 — Define X/y & class balance
Status: PASS
What I did: X = all columns except Outcome; y = Outcome. Printed columns and
normalized class balance for train and test.
Self-test run: `python train.py`
Result: X.columns = [Pregnancies, Glucose, BloodPressure, SkinThickness,
Insulin, BMI, DiabetesPedigreeFunction, Age]. Class balance train 0.6515/0.3485,
test 0.6494/0.3506 — nearly identical (stratify worked).
Acceptance met? yes.

## M5 — Train Model A (unrestricted)
Status: PASS
What I did: `DecisionTreeClassifier(random_state=42)`, no depth cap.
Self-test run: `python train.py`
Result: depth=14, leaves=111, train_acc=1.0000, test_acc=0.6818, gap=0.3182.
Acceptance met? yes — perfect train fit vs 0.68 test = 0.3182 gap clearly
demonstrates overfitting before Model B is introduced.

## M6 — Evaluate Model A
Status: PASS
What I did: accuracy, precision, recall, F1, confusion matrix on the test set.
Self-test run: `python evaluate.py`
Result: acc=0.6818, precision=0.5532, recall=0.4815, f1=0.5149,
confusion_matrix=[[79,21],[28,26]].
Acceptance met? yes — all 5 metrics logged.

## M7 — Train Model B (max_depth=3)
Status: PASS
What I did: `DecisionTreeClassifier(max_depth=3, random_state=42)`.
Self-test run: `python train.py`
Result: depth=3, leaves=7, train_acc=0.7687, test_acc=0.6883, gap=0.0804.
Acceptance met? yes — depth cap applied (assert get_depth()<=3 passed).

## M8 — Evaluate Model B
Status: PASS
What I did: same 5 metrics on the test set.
Self-test run: `python evaluate.py`
Result: acc=0.6883, precision=0.6364, recall=0.2593, f1=0.3684,
confusion_matrix=[[92,8],[40,14]].
Acceptance met? yes. (Model B is conservative — high precision, low recall —
predicting fewer positives; a real characteristic of the shallow tree.)

## M9 — Compare A vs B
Status: PASS
What I did: built side-by-side comparison table (accuracy, precision, recall,
F1, train acc, train-test gap, depth, leaves) and asserted gap_B < gap_A.
Self-test run: `python evaluate.py`
Result:
| Metric         | Model A | Model B |
| Test Accuracy  | 0.6818  | 0.6883  |
| Precision      | 0.5532  | 0.6364  |
| Recall         | 0.4815  | 0.2593  |
| F1-score       | 0.5149  | 0.3684  |
| Train Accuracy | 1.0000  | 0.7687  |
| Train-Test Gap | 0.3182  | 0.0804  |
| Depth          | 14      | 3       |
| Leaves         | 111     | 7       |
Acceptance met? yes — Model B's train-test gap (0.0804) is far smaller than
Model A's (0.3182), with near-identical test accuracy. This is exactly the
expected outcome of capping depth: much less overfitting at ~equal test
accuracy. Assert `gap_B < gap_A` passed.

## M10 — Feature importance
Status: PASS (after leakage fix — see M2 correction note)
What I did: `interpret.py` reads `.feature_importances_` from both trained
models, sorts them, writes bar charts (feature_importance_a.png /
feature_importance_b.png) and `feature_importance.md` with a comparison, and
asserts Glucose/BMI rank highly in both.
Self-test run: `python interpret.py`
Result:
- Model A: Glucose 0.3555, BMI 0.1786, Age 0.1271, BloodPressure 0.0977,
  DiabetesPedigreeFunction 0.0920, Insulin 0.0697, Pregnancies 0.0641,
  SkinThickness 0.0153.
- Model B: Glucose 0.6268, BMI 0.1999, Age 0.1413, Insulin 0.0320, others 0.0.
Acceptance met? yes — Glucose and BMI are the top-2 features in BOTH models, as
expected for the Pima dataset. Values are real (sum to 1.0 per model) and the
assertions passed.

## M11 — Streamlit UI
Status: PASS
What I did: `app.py` — radio toggle between Model A / Model B; a metrics
comparison table (both models side by side); the selected model's confusion
matrix + feature-importance bar chart; an A-vs-B feature-importance table; and a
live-prediction form whose sliders are bounded by each feature's real min/max
(zeros excluded). All numbers are read from metrics.json — no hardcoded metrics.
Replaced the deprecated `use_container_width=True` with `width='stretch'`.
Self-test run: `python selftest.py`
Result: feature bounds valid (min<max) for all 8 features, e.g. Glucose
[44,199], Insulin [14,846], BMI [18.2,67.1]; both models load and return valid
predictions + calibrated probabilities on a mid-range row; metrics.json has
every field the UI reads.
Acceptance met? yes.

## M12 — End-to-end run test
Status: PASS
What I did: (1) launched `streamlit run app.py --server.headless true` — server
started, `/_stcore/health` returned 200 `ok`, no runtime errors (only a
deprecation warning, since fixed). (2) Added `e2e_test.py` using Streamlit's
`AppTest` harness to run the script in-process.
Self-test run: `python e2e_test.py`
Result: app ran with no exception; toggle options = ['Model A (unrestricted)',
'Model B (max_depth=3)']; on-screen metric table values matched metrics.json
accuracies (0.6818 / 0.6883); switching to Model B raised no exception. "[M12] PASS".
Acceptance met? yes — no runtime errors and on-screen numbers match metrics.json.

## M13 — Docs
Status: PASS
What I did: wrote `README.md` (setup, run order, data-source note, zero-as-
missing handling incl. the leakage-fix note, the A-vs-B results table, and what
the comparison demonstrates about depth/overfitting). Added `.gitignore`.
Self-test run: reviewed README against metrics.json; full pipeline re-run
`train -> evaluate -> interpret -> selftest -> e2e_test` (exit 0).
Acceptance met? yes — README documents setup/run/data-source and the A-vs-B
overfitting summary; numbers match metrics.json.

---

# FINAL AUTONOMOUS AUDIT

**Did every milestone log a PASS?**
Yes. M1–M13 are all logged PASS. M10 is "PASS (after leakage fix)" — it initially
surfaced a red flag (Insulin dominating feature importance) which was root-caused
and fixed before completion, not ignored.

**Was the zero-as-missing issue actually fixed, or just reported and ignored?**
Actually fixed. `data_utils.mark_missing` converts impossible zeros to NaN;
`compute_medians` (fit on the TRAIN split only) + `apply_medians` impute them.
The M2 re-audit shows 0 zeros remaining in all five columns
(Glucose/BloodPressure/SkinThickness/Insulin/BMI). Pregnancies is left alone (0
is valid there).

**Does Model B genuinely show a smaller train-test accuracy gap than Model A?**
Yes — verified from metrics.json: Model A gap = **0.3182** (train 1.0000, test
0.6818); Model B gap = **0.0804** (train 0.7687, test 0.6883). Model B overfits
~4x less at essentially equal test accuracy. `evaluate.py` asserts gap_B < gap_A.

**Does `feature_importance.md` reflect real numbers from both trained models?**
Yes. `interpret.py` reads `.feature_importances_` off the loaded pickles and
writes them; values sum to 1.0 per model. Top-2 for both: Glucose (A 0.3555 /
B 0.6268) and BMI (A 0.1786 / B 0.1999) — the expected strong Pima predictors.

**Does the UI, launched fresh, correctly show both models and let the user switch?**
Yes. Headless `streamlit run app.py` served with `/_stcore/health` = 200 and no
runtime errors. `e2e_test.py` (Streamlit AppTest) confirms: no exception on load,
radio options are exactly the two models, on-screen metric table matches
metrics.json, and switching to Model B raises no exception.

**Is there any hardcoded/fake metric anywhere in the code?**
No. Grepped the `.py` sources for the specific metric literals and accuracy
assignments — no matches. All metrics are computed at runtime and read from
metrics.json by the UI/tests.

**Final verdict: PROJECT COMPLETE.**
All 13 milestones pass their acceptance criteria; the full pipeline
(train -> evaluate -> interpret -> selftest -> e2e_test) reproduces from scratch
with exit code 0; the overfitting comparison and feature-importance findings are
real and self-verified.
