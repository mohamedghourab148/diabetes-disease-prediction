# Diabetes Disease Prediction using Machine Learning

A supervised machine learning project that predicts whether a patient has diabetes from routine clinical and demographic features. The project covers exploratory data analysis, data cleaning, preprocessing, dimensionality reduction (PCA), training and tuning nine classification algorithms (with and without PCA), and final model selection on a held-out test set.

**Team:** Nour Waleed, Hagar Ali, Mohamed Sameh, Ahmed Khalid, Abdelrahman Emad

## Dataset

`diabetes_prediction_dataset.csv` — 100,000 patient records with the following columns:

| Column | Description |
|---|---|
| `gender` | Male / Female / Other |
| `age` | Patient age |
| `hypertension` | 0 / 1 |
| `heart_disease` | 0 / 1 |
| `smoking_history` | never, former, current, No Info, etc. |
| `bmi` | Body mass index |
| `HbA1c_level` | Average blood sugar (glycated hemoglobin) |
| `blood_glucose_level` | Blood glucose level |
| `diabetes` | Target: 0 = no diabetes, 1 = diabetes |

The target is imbalanced — after cleaning, only ~8.8% of records are positive for diabetes — so evaluation relies on balanced accuracy, precision, recall (sensitivity), and F1 score rather than raw accuracy alone.

## Data Cleaning

- Removed exact duplicate rows.
- Dropped the rare `Other` gender category (18 rows, no positive diabetes cases).
- Kept the `No Info` smoking-history category, since it makes up a large share of the data.
- Outliers (IQR method) in BMI, HbA1c, and blood glucose were **retained**, since extreme values can reflect genuine high-risk patients rather than data-entry errors.

## Preprocessing & Splits

- 60% train / 20% validation / 20% test, stratified on the target to preserve the ~8.8% positive rate in every split.
- Numeric features (`age`, `bmi`, `hba1c_level`, `blood_glucose_level`) — `StandardScaler`.
- Categorical features (`gender`, `smoking_history`) — `OneHotEncoder`.
- Binary features (`hypertension`, `heart_disease`) — passed through unchanged.
- A parallel PCA pipeline was built on top of the same preprocessing, reducing 14 processed features down to **8 principal components** while retaining **~95.9%** of the variance.

## Models

Each model below was trained and evaluated **with and without PCA**:

- Logistic Regression
- MLP (Multi-Layer Perceptron)
- Linear SVM
- RBF (Gaussian) SVM — tuned with both **Grid Search** and **Particle Swarm Optimization (PSO)**
- Naive Bayes
- Random Forest
- Gradient Boosting
- AdaBoost
- XGBoost

Class imbalance was addressed with `class_weight="balanced"` (or the XGBoost equivalent) where supported, and each model was scored on the validation set with accuracy, balanced accuracy, precision, sensitivity, F1 score, and a confusion matrix.

## Results

The final model was selected from validation results using **Balanced Accuracy**, then evaluated once on the untouched test set.

**Selected model: XGBoost (no PCA)**

| Metric | Score |
|---|---|
| Accuracy | 0.920 |
| Balanced Accuracy | 0.896 |
| Precision | 0.528 |
| Sensitivity / Recall | 0.866 |
| F1 Score | 0.656 |

Test confusion matrix:

| | Predicted: No Diabetes | Predicted: Diabetes |
|---|---|---|
| **Actual: No Diabetes** | 16,219 | 1,311 |
| **Actual: Diabetes** | 227 | 1,469 |

Notes from the analysis: Gradient Boosting (no PCA) achieved the highest test F1 score among the recorded outputs, while XGBoost, AdaBoost, and Random Forest had the strongest balanced-accuracy/sensitivity tradeoffs. PCA did not consistently improve results across models — most ensemble methods performed as well or better without it.

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for a diagram of the full pipeline.

## Repository Structure

```
.
├── Task2_final.ipynb                          # Full notebook: EDA, cleaning, preprocessing, PCA, model training, evaluation
├── diabetes_prediction_dataset.csv             # Raw dataset (100,000 rows)
├── Task2_Report_Doc_final.docx                 # Written report with methodology and results
├── Task 2 description_MachineLearning.docx     # Original assignment brief
├── requirements.txt                            # Python dependencies
├── ARCHITECTURE.md                             # Pipeline / architecture overview
└── README.md
```

## Running the Notebook

```bash
pip install -r requirements.txt
jupyter notebook Task2_final.ipynb
```

Run all cells top to bottom — the notebook loads `diabetes_prediction_dataset.csv` from the repo root, so keep the CSV alongside the notebook.
