# HR Employee Attrition Analysis

Predicting and explaining employee attrition on the IBM HR Analytics dataset, using a decision tree, SVM and XGBoost, plus K-Means employee segmentation.

<img width="1170" height="598" alt="image" src="https://github.com/user-attachments/assets/b17b7736-9837-45f0-92a0-35d2cc9190f5" />


## Overview

This project answers two questions:

1. **Who is most likely to leave?** Four supervised models are compared on a held-out test set.
2. **What separates leavers from stayers?** Exploratory analysis, feature importance and K-Means segmentation identify the groups and factors linked to attrition.

The focus is on a **leakage-free evaluation**: one stratified train/test split, SMOTE applied to training data only, and metrics that suit an imbalanced target (recall, F1, ROC-AUC) instead of accuracy alone.

## Key results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic regression (baseline) | 0.776 | 0.373 | 0.596 | 0.459 | 0.785 |
| Decision tree | 0.769 | 0.343 | 0.489 | 0.404 | 0.654 |
| SVM (RBF) | 0.813 | 0.431 | 0.532 | 0.476 | 0.765 |
| **XGBoost** | 0.867 | 0.700 | 0.298 | 0.418 | **0.793** |

Test set: 294 employees, 47 of whom left. Full numbers are in `model_results.csv`.

![Model comparison](images/02_model_comparison.png)

**Findings**

- Attrition is **30.5% with overtime vs 10.4% without**.
- Employees aged 25 or under (35.8%) and in the lowest income quartile (29.3%) leave most often.
- XGBoost ranks employees best (ROC-AUC 0.79) and is the most precise, but catches only 30% of leavers. SVM has the best F1.
- A simple logistic regression is within 0.01 AUC of XGBoost, so extra model complexity adds little on this data.

## Sample output

### Top drivers (XGBoost feature importance)

![Feature importance](images/03_feature_importance.png)
#<img width="1040" height="598" alt="image" src="https://github.com/user-attachments/assets/3ec3f80a-20f0-41ee-bcd3-3bfaaba06fec" />


### XGBoost confusion matrix

![Confusion matrix](images/04_confusion_matrix_xgboost.png)

Of 20 employees flagged as likely to leave, 14 did. 33 of the 47 actual leavers were missed.

### K-Means employee segments (k = 4)

![K-Means segments](images/05_kmeans_segments.png)

| Segment | Employees | Attrition | Avg age | Avg income | Avg tenure (yrs) |
|---|---|---|---|---|---|
| 0: Mid-career core | 819 | 16.5% | 35.0 | 4,174 | 5.3 |
| 1: Established mid-level | 319 | 17.2% | 36.5 | 6,794 | 7.2 |
| 2: Senior, high pay | 249 | 5.6% | 46.0 | 15,083 | 13.8 |
| 3: Early-career, low pay | 83 | 39.8% | 30.4 | 2,626 | 2.9 |

Clusters were built without the attrition label. Silhouette scores are low (about 0.1), so treat the segments as a rough guide.

## Method

1. **Data preparation:** drop constant columns (`EmployeeCount`, `StandardHours`, `Over18`) and the ID column (`EmployeeNumber`); one-hot encode categoricals (44 features). No missing values or duplicates.
2. **Split:** 80/20 stratified split with a fixed seed. The test set is untouched until final scoring.
3. **Pipeline:** `StandardScaler`, then `SMOTE` (training folds only), then the classifier.
4. **Tuning:** `GridSearchCV` with 5-fold stratified cross-validation, optimising F1 for the leaver class.
5. **Models:** logistic regression (baseline), decision tree, SVM (RBF), XGBoost.
6. **Segmentation:** K-Means on scaled features; attrition compared across clusters afterwards.

## Getting started

```bash
git clone https://github.com/SatyaPraveenKumarreddyYalla/<repository-name>.git
cd <repository-name>
pip install -r requirements.txt

# Download the public IBM HR dataset (1,470 rows)
curl -L -o hr.csv https://raw.githubusercontent.com/IBM/employee-attrition-aif360/master/data/emp_attrition.csv

python hr_attrition_analysis.py
```

The script prints the model comparison, confusion matrix, top drivers and K-Means segment profile, and writes `model_results.csv` and `kmeans_segments.csv`.

## Repository contents

```
hr_attrition_analysis.py   # full pipeline: models + K-Means
model_results.csv          # test-set metrics
kmeans_segments.csv        # segment profiles
requirements.txt
images/                    # sample output charts
```

## Limitations

- The dataset is a synthetic IBM sample, so findings may not hold in a real organisation.
- Only 47 leavers are in the test set, so metrics shift noticeably with a different split.
- The data is a single snapshot, so it cannot show change over time.
- Feature importance and group differences show association, not cause.
- Using such a model on real employees requires privacy, fairness and governance review. It should prioritise conversations, not make decisions about individuals.

## Next steps

Repeated cross-validation, decision-threshold tuning to trade recall against precision, SHAP explanations, and a Power BI dashboard of the segments.

## Author

**Satya Praveen Kumar Reddy Yalla**  
GitHub: [SatyaPraveenKumarreddyYalla](https://github.com/SatyaPraveenKumarreddyYalla)

## Data source

IBM HR Analytics Employee Attrition & Performance (public sample dataset).
