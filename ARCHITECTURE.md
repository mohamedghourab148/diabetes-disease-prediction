# Architecture & Pipeline Overview

This document describes the end-to-end pipeline implemented in `Task2_final.ipynb`, from raw data to the final selected model.

## Pipeline Diagram

```
┌───────────────────────────┐
│ diabetes_prediction_       │
│ dataset.csv (100,000 rows) │
└──────────────┬─────────────┘
               │
               ▼
┌─────────────────────────────────────────────┐
│ 1. EXPLORATORY DATA ANALYSIS                 │
│   - shape, dtypes, missing values             │
│   - class balance (diabetes ≈ 8.8% positive)  │
│   - categorical value counts (gender,         │
│     smoking_history)                          │
│   - numeric distributions & outlier scan      │
└──────────────┬────────────────────────────────┘
               │
               ▼
┌─────────────────────────────────────────────┐
│ 2. DATA CLEANING                              │
│   - drop exact duplicate rows                 │
│   - drop gender == "Other" (18 rows)          │
│   - keep smoking_history == "No Info"         │
│   - reset index                               │
└──────────────┬────────────────────────────────┘
               │
               ▼
┌─────────────────────────────────────────────┐
│ 3. TRAIN / VALIDATION / TEST SPLIT            │
│   - 60% train / 20% val / 20% test            │
│   - stratified on target (preserves 8.8%      │
│     positive rate in every split)             │
└──────────────┬────────────────────────────────┘
               │
               ▼
┌─────────────────────────────────────────────┐
│ 4. PREPROCESSING (ColumnTransformer)          │
│   ┌─────────────┬────────────────────────┐   │
│   │ numeric      │ StandardScaler          │   │
│   │ (age, bmi,   │                          │   │
│   │ hba1c,       │                          │   │
│   │ glucose)     │                          │   │
│   ├─────────────┼────────────────────────┤   │
│   │ categorical  │ OneHotEncoder            │   │
│   │ (gender,     │ (handle_unknown=ignore)  │   │
│   │ smoking_hist)│                          │   │
│   ├─────────────┼────────────────────────┤   │
│   │ binary       │ passthrough              │   │
│   │ (hypertension│                          │   │
│   │ heart_disease│                          │   │
│   └─────────────┴────────────────────────┘   │
│   → 14 processed features                     │
└──────────────┬────────────────────────────────┘
               │
       ┌───────┴────────┐
       ▼                 ▼
┌─────────────┐   ┌───────────────────────────┐
│ WITHOUT PCA  │   │ WITH PCA                   │
│ (14 features)│   │ PCA(n_components=0.95)     │
│              │   │ → 8 principal components   │
│              │   │   (~95.9% variance kept)   │
└──────┬───────┘   └──────────┬──────────────────┘
       │                      │
       └──────────┬───────────┘
                   ▼
┌───────────────────────────────────────────────────┐
│ 5. MODEL TRAINING (each trained on both branches)  │
│                                                     │
│   Logistic Regression        (class_weight=balanced)│
│   MLP (Multi-Layer Perceptron)                      │
│   Linear SVM                                        │
│   RBF / Gaussian SVM  → Grid Search  &  PSO tuning   │
│   Naive Bayes                                        │
│   Random Forest              (GridSearchCV)          │
│   Gradient Boosting          (GridSearchCV)          │
│   AdaBoost                   (GridSearchCV)          │
│   XGBoost                    (class_weight=balanced) │
└──────────────┬──────────────────────────────────────┘
               │
               ▼
┌───────────────────────────────────────────────────┐
│ 6. VALIDATION-SET EVALUATION                        │
│   evaluate_model() computes, per model × PCA branch:│
│     - Accuracy, Balanced Accuracy                    │
│     - Precision, Sensitivity (Recall), F1            │
│     - Confusion Matrix (TN, FP, FN, TP)               │
│   Results collected into results_df (18 rows:        │
│   9 models × {with PCA, without PCA})                │
└──────────────┬──────────────────────────────────────┘
               │
               ▼
┌───────────────────────────────────────────────────┐
│ 7. LEARNING CURVES & COMPARISON GRAPHS              │
│   - accuracy/F1 vs. training set size per model      │
│   - PCA vs. no-PCA bar charts per metric              │
└──────────────┬──────────────────────────────────────┘
               │
               ▼
┌───────────────────────────────────────────────────┐
│ 8. FINAL MODEL SELECTION                            │
│   best_row = results_df.sort_values(                │
│       "Balanced Accuracy", ascending=False).iloc[0]  │
│   → Selected: XGBoost, no PCA                        │
│     (validation Balanced Accuracy = 0.9085)           │
└──────────────┬──────────────────────────────────────┘
               │
               ▼
┌───────────────────────────────────────────────────┐
│ 9. FINAL TEST EVALUATION                            │
│   best_model.predict(X_test_processed)               │
│   → Accuracy 0.920 | Balanced Accuracy 0.896          │
│   → Precision 0.528 | Sensitivity 0.866 | F1 0.656    │
└───────────────────────────────────────────────────┘
```

## Design Decisions

**Stratified 60/20/20 split.** With only ~8.8% positive cases, a naive split risks skewing the class ratio between train/val/test. Stratification keeps the positive rate consistent across all three sets, so validation and test metrics are comparable.

**PCA as a parallel branch, not a replacement.** Every model is trained twice — once on the full 14-feature preprocessed matrix, once on the 8-component PCA projection — so the notebook can directly compare whether dimensionality reduction helps or hurts each algorithm, as required by the assignment. In practice PCA did not consistently help; most ensemble models did as well or better on the full feature set.

**Class-imbalance handling.** Rather than resampling (SMOTE/undersampling), the project relies on `class_weight="balanced"` (or its boosting equivalent) so minority-class errors are penalized more heavily during training, combined with reporting balanced accuracy/F1/sensitivity instead of raw accuracy.

**RBF SVM hyperparameters via PSO + Grid Search.** The Gaussian-kernel SVM's `C` and `gamma` were tuned two ways — a traditional `GridSearchCV` and a Particle Swarm Optimization search (`pyswarms`) — as an explicit comparison of a metaheuristic search against exhaustive grid search.

**Model selection metric.** Balanced accuracy (not raw accuracy) drives final model selection, since raw accuracy on an imbalanced target can be misleadingly high for a model that mostly predicts the majority class.

## Tech Stack

- **Data handling:** pandas, numpy
- **Visualization:** matplotlib
- **Preprocessing / modeling:** scikit-learn (`ColumnTransformer`, `StandardScaler`, `OneHotEncoder`, `PCA`, `LogisticRegression`, `MLPClassifier`, `SVC`, `GaussianNB`, `RandomForestClassifier`, `GradientBoostingClassifier`, `AdaBoostClassifier`, `GridSearchCV`, metrics)
- **Boosting:** xgboost
- **Hyperparameter search (RBF SVM):** pyswarms (Particle Swarm Optimization)
