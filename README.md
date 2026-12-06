# 💧 Water Quality Prediction and Analysis

**VOIS AICTE Batch 2 (2026–2027) — Major Project**

A complete machine learning workflow that predicts whether a water sample is **potable (1)** or **not potable (0)** from nine chemical and physical measurements, using Logistic Regression, Decision Tree and Random Forest classifiers.

> ⚠️ **Disclaimer:** This is a learning project. Its predictions are **not** a replacement for certified laboratory water testing and must never be used to decide whether water is safe to drink.

---

## Project overview
The notebook goes from raw data to a saved model: inspection, cleaning, exploratory data analysis, leak-free preprocessing pipelines, training three classifiers, evaluation with accuracy / precision / recall / F1 / confusion matrices, feature importance, a sample prediction, and saving and reloading the trained models.

## Problem statement
Water quality depends on several measurable factors working together, and a raw spreadsheet does not show how those measurements relate to potability. Missing values and uneven class counts make the raw data tricky to use directly. The goal is to clean and prepare the dataset, train classification models, and evaluate how accurately they predict the `Potability` label.

## Dataset
`water_potability.csv` — 3,276 samples, 10 columns ([Kaggle: Water Quality, A. Kadiwal](https://www.kaggle.com/datasets/adityakadiwal/water-potability)).

| Column | Description | Missing |
|---|---|---|
| ph | Acid–base balance (0–14) | 491 (15.0%) |
| Hardness | Calcium/magnesium content | 0 |
| Solids | Total dissolved solids | 0 |
| Chloramines | Disinfectant level | 0 |
| Sulfate | Sulfate concentration | 781 (23.8%) |
| Conductivity | Electrical conductivity | 0 |
| Organic_carbon | Total organic carbon | 0 |
| Trihalomethanes | Disinfection by-products | 162 (4.9%) |
| Turbidity | Cloudiness | 0 |
| **Potability** | Target: 1 = potable, 0 = not potable | 0 |

- No duplicate rows.
- Class balance: **1,998 not potable (61%)** vs **1,278 potable (39%)**.

## Technologies used
Python 3 · Pandas · NumPy · Matplotlib · Seaborn · Scikit-learn · joblib · Jupyter Notebook

## Methodology
1. **Inspect & clean** — shape, types, missing values, duplicates, value-range checks.
2. **EDA** — class balance, missing values, feature distributions and box plots by potability, correlation heatmap.
3. **Split** — 80/20 train/test split, stratified on `Potability` (`random_state=42`).
4. **Pipelines (no data leakage)** — median imputation is fitted on the training set only, inside a scikit-learn `Pipeline`:
   - Logistic Regression: `SimpleImputer(median)` → `StandardScaler` → model
   - Decision Tree: `SimpleImputer(median)` → model (`max_depth=8, min_samples_leaf=10`)
   - Random Forest: `SimpleImputer(median)` → model (`n_estimators=300, min_samples_leaf=2`)
   - All use `class_weight="balanced"` because of the class imbalance.
5. **Evaluate** — 5-fold stratified CV F1 on the training set, then accuracy, precision, recall, F1 and confusion matrices on the held-out test set (656 samples).
6. **Feature importance** for the tree models, a **sample prediction**, and **saving/reloading** models with joblib.

## Model comparison (test set, actual results)
Precision, recall and F1 are for the potable (1) class.

| Model | Train acc. | Test acc. | Precision | Recall | F1-score | 5-fold CV F1 |
|---|---|---|---|---|---|---|
| **Random Forest** | 0.999 | 0.639 | 0.546 | 0.438 | **0.486** | **0.544** |
| Logistic Regression | 0.521 | 0.524 | 0.415 | 0.531 | 0.466 | 0.416 |
| Decision Tree | 0.695 | 0.643 | 0.583 | 0.301 | 0.397 | 0.448 |

**Best model: Random Forest** (highest test F1 and best precision/recall balance). Most important features in both tree models: **ph** and **Sulfate**.

## Repository structure
```
water-quality-prediction/
├── README.md
├── Water_Quality_Prediction.ipynb              # executed notebook
├── Water_Quality_Prediction_Presentation.pptx  # project presentation
├── water_potability.csv                        # dataset
├── requirements.txt
├── models/
│   ├── best_model.joblib          # Random Forest pipeline
│   ├── random_forest.joblib
│   ├── decision_tree.joblib
│   ├── logistic_regression.joblib
│   └── model_comparison.csv
└── visualizations/                # all charts as PNG
```

## How to run
```bash
git clone https://github.com/<your-username>/water-quality-prediction.git
cd water-quality-prediction
pip install -r requirements.txt
jupyter notebook Water_Quality_Prediction.ipynb   # then Kernel → Restart & Run All
```

Use a saved model on a new reading:
```python
import joblib, numpy as np, pandas as pd
model = joblib.load("models/best_model.joblib")
reading = pd.DataFrame([{"ph": 7.2, "Hardness": 190.0, "Solids": 20000.0, "Chloramines": 7.0,
                         "Sulfate": np.nan, "Conductivity": 420.0, "Organic_carbon": 14.0,
                         "Trihalomethanes": 66.0, "Turbidity": 3.9}])
print(model.predict(reading), model.predict_proba(reading)[:, 1])
```
Missing values (`NaN`) are imputed automatically by the saved pipeline.

## Results and limitations
- Performance is **modest**. Potable and non-potable samples overlap heavily on every feature and the linear correlations with `Potability` are close to zero, so Logistic Regression scores below the 61% "always not potable" baseline.
- The Random Forest **overfits** (train accuracy 0.999 vs test 0.639) and still misses more than half of potable test samples.
- The dataset has no information on source, location, sampling date, units or test method, and does not include key safety indicators such as microbes (E. coli), lead, arsenic or nitrates.
- **Predictions are not lab safety proof.** Only certified testing against official standards (e.g. WHO guidelines, BIS IS 10500) can establish that water is safe to drink.

**Future scope:** hyperparameter tuning, gradient boosting (XGBoost/LightGBM), threshold tuning for recall, KNN/iterative imputation, SHAP explanations, and richer real-world data.
