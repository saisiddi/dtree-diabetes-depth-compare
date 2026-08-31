# Feature Importance — Model A vs Model B

Values are Gini-based `feature_importances_` read directly from the two
trained `DecisionTreeClassifier` models. They sum to 1.0 per model.

## Model A (unrestricted)

| Feature | Importance |
|---|---|
| Glucose | 0.3555 |
| BMI | 0.1786 |
| Age | 0.1271 |
| BloodPressure | 0.0977 |
| DiabetesPedigreeFunction | 0.0920 |
| Insulin | 0.0697 |
| Pregnancies | 0.0641 |
| SkinThickness | 0.0153 |

## Model B (max_depth=3)

| Feature | Importance |
|---|---|
| Glucose | 0.6268 |
| BMI | 0.1999 |
| Age | 0.1413 |
| Insulin | 0.0320 |
| Pregnancies | 0.0000 |
| BloodPressure | 0.0000 |
| SkinThickness | 0.0000 |
| DiabetesPedigreeFunction | 0.0000 |

## Comparison

- **Model A** distributes importance across many features because its deep tree
  (14 levels, 111 leaves) keeps splitting
  on secondary features to memorize the training set.
- **Model B** is forced to spend its 3 levels
  (7 leaves) on only the most discriminative features,
  so importance concentrates on the top predictors.
- Top-3 features — Model A: ['Age', 'BMI', 'Glucose']; Model B: ['Age', 'BMI', 'Glucose'].
- **Glucose** and **BMI** are well-documented strong predictors for the Pima
  dataset. Model A top-3 contains ['BMI', 'Glucose'] of them;
  Model B top-3 contains ['BMI', 'Glucose'] of them.

Model B's reliance on the clinically meaningful features (rather than noise
features that only help on the training set) is another view of why it
generalizes better than Model A.
