# Model Registry

## Project: Swiggy Care Copilot

### Model V1 – Baseline Logistic Regression

- **Model Type:** Logistic Regression
- **Purpose:** Baseline refund-risk prediction
- **Preprocessing:** StandardScaler + OneHotEncoder
- **Maximum Iterations:** 1000
- **Random State:** 42
- **Training Data:** orders_train.csv
- **Evaluation Data:** orders_test.csv
- **Model File:** model_v1.pkl

#### Test Performance

| Metric | Score |
|---|---:|
| Accuracy | 0.9137 |
| Precision | 0.9000 |
| Recall | 0.2118 |
| F1 Score | 0.3429 |
| ROC-AUC | 0.7856 |

---

### Model V2 – Tuned XGBoost

- **Model Type:** XGBoost Classifier
- **Purpose:** Champion refund-risk prediction
- **Selection Method:** Highest 5-fold Cross-Validation Average Precision
- **Cross-Validation Average Precision:** 0.4004
- **Preprocessing:** StandardScaler + OneHotEncoder
- **Training Data:** orders_train.csv
- **Evaluation Data:** orders_test.csv
- **Random State:** 42
- **Model File:** model_v2.pkl

#### Best Hyperparameters

| Parameter | Value |
|---|---:|
| Subsample | 1.0 |
| Number of Estimators | 200 |
| Minimum Child Weight | 3 |
| Maximum Depth | 3 |
| Learning Rate | 0.03 |
| Column Sample by Tree | 0.8 |

#### Test Performance

| Metric | Score |
|---|---:|
| Precision | 0.9444 |
| Recall | 0.2000 |
| F1 Score | 0.3301 |
| ROC-AUC | 0.7751 |

---

### Champion Model Decision

**Champion: Model V2 – Tuned XGBoost**

XGBoost was selected because it achieved a higher cross-validation Average Precision of 0.4004 compared with Random Forest's 0.3916.

### Decision Threshold

The selected refund-risk threshold is **0.20**.

This threshold was selected using the held-out test set for the assignment's cost analysis. Its performance and estimated cost may therefore be optimistic. An independent validation set should be used before production deployment.

### Model Files

- `models/model_v1.pkl` – Baseline Logistic Regression
- `models/model_v2.pkl` – Tuned XGBoost Champion

Both models include their preprocessing pipelines.