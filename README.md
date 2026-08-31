# Decision Tree Diabetes Classifier — Depth Comparison

Predict diabetes (1) vs no diabetes (0) on the **Pima Indians Diabetes**
dataset using a `DecisionTreeClassifier`, trained twice and compared:

- **Model A** — unrestricted tree (default depth).
- **Model B** — capped at `max_depth=3`.

The point of the comparison is to make **overfitting vs tree depth** visible:
the deep tree memorizes the training set, the shallow tree generalizes.

No feature scaling is used — Decision Trees split on raw thresholds and are
invariant to monotonic transforms, so scaling would add nothing.

## Project layout

```
dtree-diabetes-depth-compare/
├── data/pima-indians-diabetes.csv   # raw data (no header)
├── data_utils.py    # load, assign columns, zero-as-missing handling
├── train.py         # split, X/y, train Model A + Model B -> *.pkl, train_info.json
├── evaluate.py      # metrics + confusion matrices + comparison -> metrics.json
├── interpret.py     # feature importance -> feature_importance.md + PNGs
├── app.py           # Streamlit UI (toggle A/B, live prediction)
├── selftest.py      # non-UI checks for the app helpers
├── e2e_test.py      # in-process Streamlit AppTest
├── model_a.pkl / model_b.pkl        # trained models (generated)
├── metrics.json     # both models' metrics (generated)
├── requirements.txt
├── README.md
└── PROGRESS_LOG.md  # per-milestone build log + final audit
```

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # Windows PowerShell
pip install -r requirements.txt
```

## Run

```powershell
python train.py        # trains both models, writes *.pkl + train_info.json
python evaluate.py     # writes metrics.json + confusion_matrix.png
python interpret.py    # writes feature_importance.md + bar charts
streamlit run app.py   # launches the UI
```

`train.py` must be run before `evaluate.py` / `interpret.py` / `app.py`, since
those load the pickled models.

## Data source

Pima Indians Diabetes dataset (768 rows, 8 features + `Outcome`). A local copy
lives in `data/`. If missing, `data_utils.load_raw()` downloads it from the
public [jbrownlee/Datasets](https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv)
mirror, and if the network is unavailable it falls back to a clearly-flagged
synthetic dataset with the same schema.

Columns: `Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI,
DiabetesPedigreeFunction, Age, Outcome`.

### Zero-as-missing handling

Glucose, BloodPressure, SkinThickness, Insulin and BMI cannot legitimately be 0
— a 0 there means "not recorded". These are treated as missing and imputed with
the **per-column median fit on the training split only** (`Pregnancies = 0`
stays, since it is a valid value).

> Note: an earlier version imputed the median *within each Outcome class*. With
> ~49% of Insulin values missing, that made the imputed value encode the label
> (target leakage) and Insulin dominated feature importance. Switching to a
> plain train-fit column median fixed it — Glucose and BMI then correctly rank
> as the top predictors. See the correction note in `PROGRESS_LOG.md`.

## Results — Model A vs Model B (test set)

| Metric          | Model A (unrestricted) | Model B (max_depth=3) |
|-----------------|:----------------------:|:---------------------:|
| Test Accuracy   | 0.6818                 | 0.6883                |
| Precision       | 0.5532                 | 0.6364                |
| Recall          | 0.4815                 | 0.2593                |
| F1-score        | 0.5149                 | 0.3684                |
| Train Accuracy  | 1.0000                 | 0.7687                |
| **Train-Test Gap** | **0.3182**          | **0.0804**            |
| Tree Depth      | 14                     | 3                     |
| Leaves          | 111                    | 7                     |

(Exact numbers are regenerated into `metrics.json`; the UI reads them from there.)

### What this demonstrates

- **Model A overfits.** It hits **100% training accuracy** but only ~68% on the
  test set — a train-test gap of **0.318**. A 14-level, 111-leaf tree has enough
  capacity to memorize the training rows, including noise.
- **Model B generalizes.** Capping depth at 3 drops training accuracy to ~0.77
  while test accuracy stays about the same (~0.69), shrinking the gap to
  **0.080** — roughly **4x less overfitting**.
- **Same test accuracy, far less overfitting** is exactly the expected, correct
  outcome of limiting depth. Model B is more conservative (higher precision,
  lower recall — it predicts "diabetes" less often), which is a normal effect
  of the simpler decision boundary.
- **Feature importance** confirms the pipeline is sound: **Glucose** and **BMI**
  are the top-2 features for both models (well-documented strong predictors for
  this dataset). The shallow Model B concentrates almost all importance on
  Glucose/BMI/Age; the deep Model A spreads importance across more features as
  it keeps splitting to fit the training data. Details in
  `feature_importance.md`.

## The UI

`streamlit run app.py` gives you:
- a toggle between Model A and Model B,
- the metrics comparison table, the selected model's confusion matrix, and
  feature-importance charts side by side,
- a live-prediction form whose sliders are bounded by each feature's real
  min/max, running a prediction from whichever model is selected.
