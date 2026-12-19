## 5. Hyperparameter Tuning

### 5.1 Evaluation Metric

The dataset is imbalanced, with only 10.675% of orders having a refund request. Therefore, Average Precision was selected as the scoring metric for hyperparameter tuning.

Average Precision evaluates the precision-recall trade-off across different classification thresholds. It is more informative than accuracy for this imbalanced classification problem.

Both hyperparameter searches used 5-fold stratified cross-validation on the training dataset, with `random_state=42`.

### 5.2 Random Forest — GridSearchCV

GridSearchCV was used to tune the Random Forest classifier over two hyperparameters:

| Hyperparameter | Values |
|---|---|
| n_estimators | 100, 200, 300 |
| max_depth | None, 10, 20 |

The grid evaluated 3 × 3 = 9 parameter combinations, resulting in 45 model fits across five cross-validation folds.

**Best parameters:**

```python
{
    'classifier__max_depth': 10,
    'classifier__n_estimators': 300
}
```

**Best cross-validation Average Precision:** 0.3916

### 5.3 XGBoost — RandomizedSearchCV

RandomizedSearchCV was used to tune the XGBoost classifier.

The search space contained six hyperparameters:

| Hyperparameter | Candidate values |
|---|---|
| n_estimators | 100, 200, 300 |
| max_depth | 3, 4, 5 |
| learning_rate | 0.03, 0.05, 0.1 |
| subsample | 0.8, 1.0 |
| colsample_bytree | 0.8, 1.0 |
| min_child_weight | 1, 3, 5 |

The search space contained 324 possible combinations. With `n_iter=10`, RandomizedSearchCV evaluated 10 sampled combinations, resulting in 50 model fits across five cross-validation folds.

**Best parameters:**

```python
{
    'classifier__subsample': 1.0,
    'classifier__n_estimators': 200,
    'classifier__min_child_weight': 3,
    'classifier__max_depth': 3,
    'classifier__learning_rate': 0.03,
    'classifier__colsample_bytree': 0.8
}
```

**Best cross-validation Average Precision:** 0.4004

### 5.4 Tuned Model Test Results

Both tuned models were evaluated on the held-out test dataset using their respective `best_estimator_` pipelines.

| Model | Test Precision | Test Recall | Test F1 | Test ROC-AUC |
|---|---:|---:|---:|---:|
| Tuned Random Forest | 0.9375 | 0.1765 | 0.2970 | 0.7575 |
| Tuned XGBoost | 0.9444 | 0.2000 | 0.3301 | 0.7751 |

### 5.5 Model Comparison and Champion Selection

| Model | CV Average Precision |
|---|---:|
| Tuned Random Forest | 0.3916 |
| Tuned XGBoost | **0.4004** |

**Tuned XGBoost was selected as the champion model** because it achieved the higher cross-validation Average Precision of 0.4004, compared with 0.3916 for Tuned Random Forest.

The tuned XGBoost model also achieved a test ROC-AUC of 0.7751 and an F1 score of 0.3301.

The champion was selected using cross-validation performance rather than test-set metrics, as required by the modelling procedure.





## 6. Decision Threshold Optimization Using Business Cost

### 6.1 Business Cost Assumptions

The default classification threshold of 0.5 was not necessarily optimal for the refund-risk prediction problem.

The business cost of incorrect predictions was defined as follows:

| Prediction Error | Business Impact | Cost |
|---|---|---:|
| False Positive (FP) | Unnecessary proactive order check | ₹15 |
| False Negative (FN) | Refund that could not be prevented | ₹120 |

The total business cost was calculated using:

**Total Cost = (FP × ₹15) + (FN × ₹120)**

A false negative is eight times more expensive than a false positive. Therefore, identifying potential refund cases is particularly important.

### 6.2 Threshold Evaluation

The champion model, Tuned XGBoost, was evaluated at four classification thresholds: 0.2, 0.3, 0.4 and 0.5.

| Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Total Cost (₹) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.2 | 641 | 74 | 47 | 38 | 0.3393 | 0.4471 | 0.3858 | **6,750** |
| 0.3 | 696 | 19 | 57 | 28 | 0.5957 | 0.3294 | 0.4242 | 7,125 |
| 0.4 | 707 | 8 | 62 | 23 | 0.7419 | 0.2706 | 0.3966 | 7,560 |
| 0.5 | 714 | 1 | 68 | 17 | 0.9444 | 0.2000 | 0.3301 | 8,175 |

### 6.3 Optimal Threshold Selection

The comparison shows that threshold 0.2 produces the lowest total business cost.

**Selected decision threshold: 0.2**

**Minimum total business cost: ₹6,750**

At this threshold:

- True Negatives: 641
- False Positives: 74
- False Negatives: 47
- True Positives: 38
- Precision: 0.3393
- Recall: 0.4471
- F1 Score: 0.3858

### 6.4 Business Interpretation

A lower threshold increases the number of orders flagged as potential refund risks.

At threshold 0.2, the model identifies more actual refund cases than at the default threshold of 0.5. This improves recall from 0.2000 to 0.4471.

Although this produces more false positives and reduces precision, the cost of a false positive (₹15) is considerably lower than the cost of a false negative (₹120).

Consequently, threshold 0.2 provides the lowest total business cost among the evaluated thresholds.

The threshold is selected based on the specified business-cost objective rather than maximizing accuracy or F1 score.

**Implementation decision:** The selected risk threshold will be used as `RISK_THRESHOLD = 0.2` in the prediction module.





## Step 7: Regularization and Model Interpretation

### 7.1 L1 and L2 Regularization

L1 and L2 regularization were applied to Logistic Regression to examine feature coefficients and understand the effect of regularization on model complexity.

Both models used `C = 1.0`.

| Regularization | Zero Coefficients |
|---|---:|
| L1 | 0 |
| L2 | 0 |

**Observations:**

- L1 regularization did not reduce any feature coefficients exactly to zero.
- Therefore, no features were completely eliminated by L1 regularization.
- L2 regularization also retained non-zero coefficients for all features.
- At the selected regularization strength, both approaches retained the complete feature set.

### 7.2 Random Forest Feature Importance

A Random Forest classifier with 200 trees was trained to examine feature importance.

**Out-of-Bag (OOB) Score: 0.9047**

The following table shows the ten most important features based on impurity-based feature importance.

| Feature | Importance |
|---|---:|
| delay_ratio | 0.103635 |
| delay_min | 0.100187 |
| actual_delivery_min | 0.083481 |
| value_per_item | 0.051345 |
| order_value_inr | 0.049992 |
| restaurant_rating | 0.049018 |
| avg_order_value_inr | 0.047390 |
| delivery_distance_km | 0.046974 |
| customer_tenure_days | 0.046913 |
| promised_eta_min | 0.041831 |

**Interpretation:**

Delivery-related features are particularly influential in the Random Forest model.

- `delay_ratio` and `delay_min` are the two strongest features.
- `actual_delivery_min` also has substantial importance.
- Order value and restaurant rating contribute additional predictive information.

This suggests that delivery delays and order-related characteristics are important signals for refund prediction.

### 7.3 Permutation Feature Importance

Permutation importance was calculated on the held-out test dataset using ROC-AUC as the scoring metric and 10 repetitions.

The same ten features identified by impurity-based importance were evaluated.

| Feature | Permutation Importance |
|---|---:|
| delay_ratio | 0.040350 |
| restaurant_rating | 0.023054 |
| delay_min | 0.021974 |
| actual_delivery_min | 0.015928 |
| avg_order_value_inr | 0.005767 |
| value_per_item | 0.000343 |
| customer_tenure_days | -0.000514 |
| order_value_inr | -0.002720 |
| promised_eta_min | -0.003093 |
| delivery_distance_km | -0.005557 |

**Interpretation:**

- `delay_ratio` has the highest permutation importance, confirming its predictive contribution.
- `restaurant_rating`, `delay_min`, and `actual_delivery_min` also contribute positively.
- `avg_order_value_inr` has a smaller positive contribution.
- `value_per_item` has almost no measurable contribution.
- Negative permutation importance for some features indicates that shuffling those features slightly improved ROC-AUC. They may contain weak or redundant predictive information.

Permutation importance provides a useful cross-check against impurity-based importance because it evaluates the effect of disrupting each feature on model performance.

### 7.4 Overall Findings

The regularization and feature-importance analysis produced the following conclusions:

1. Neither L1 nor L2 regularization produced any exactly zero coefficients at the selected regularization strength.
2. Delivery-related features, particularly `delay_ratio`, `delay_min`, and `actual_delivery_min`, are important predictors of refund requests.
3. Permutation importance confirmed the importance of delivery delays and restaurant ratings.
4. Some features identified by impurity importance had negligible or negative permutation importance, suggesting limited independent predictive value.
5. The Random Forest achieved an OOB score of 0.9047.

**Business implication:**

Swiggy Care Copilot should pay particular attention to delivery delays and restaurant ratings when identifying orders with elevated refund risk. These signals can help prioritize potentially problematic orders for proactive customer support.







## Step 8: Fairness Analysis

### 8.1 Objective

Fairness analysis was performed to evaluate whether the tuned XGBoost refund-risk model produces different prediction outcomes for customers belonging to Metro and Tier-2 cities.

The analysis used:
- Champion model: Tuned XGBoost.
- Evaluation dataset: Held-out test dataset.
- Test sample size: 800 orders.
- Decision threshold: 0.20.

An order was classified as high-risk when its predicted refund probability was greater than or equal to 0.20.

### 8.2 Fairness Metrics by City Group

| Metric | Metro | Tier-2 |
|---|---:|---:|
| Sample Size | 634 | 166 |
| Actual Refunds | 67 | 18 |
| Predicted High-Risk Orders | 79 | 33 |
| Risk Share | 12.46% | 19.88% |
| Recall | 43.28% | 50.00% |
| Precision | 36.71% | 27.27% |

**Metric definitions:**

- **Risk Share:** Percentage of orders classified as high-risk within each city group.
- **Recall:** Percentage of actual refund requests correctly identified by the model.
- **Precision:** Percentage of predicted high-risk orders that were actual refund requests.

### 8.3 Absolute Group Differences

The absolute differences between Metro and Tier-2 were calculated as follows:

| Metric | Absolute Difference |
|---|---:|
| Risk Share | 0.0742 |
| Recall | 0.0672 |
| Precision | 0.0944 |

### 8.4 Interpretation

The fairness analysis highlights several differences between the two city groups.

1. **Risk Share:** Tier-2 has a higher predicted risk share (19.88%) compared with Metro (12.46%). This indicates that the model flags a larger proportion of Tier-2 orders as high-risk.

2. **Recall:** Tier-2 has a recall of 50.00%, compared with 43.28% for Metro. The model identifies a slightly larger proportion of actual refund requests in Tier-2.

3. **Precision:** Metro has a higher precision of 36.71%, compared with 27.27% for Tier-2. Therefore, a larger proportion of Metro's predicted high-risk orders correspond to actual refund requests.

4. **Group differences:** The observed gaps indicate that the model's prediction outcomes differ across the two city groups and should be monitored.

### 8.5 Limitations

- The Tier-2 test group contains only 18 actual refund cases. Therefore, its recall estimate may be less stable.
- The analysis evaluates only two city groups and does not establish the cause of the observed differences.
- A difference in risk share, recall, or precision alone does not establish unfair treatment.
- The decision threshold of 0.20 was selected by comparing costs on the held-out test set in Step 6. Consequently, these fairness results should be treated as exploratory rather than independent validation. The threshold should be validated using a separate validation dataset before production use.

### 8.6 Conclusion

The tuned XGBoost model demonstrates different refund-risk prediction patterns across Metro and Tier-2 cities.

Tier-2 has a higher predicted risk share and recall, while Metro has higher precision.

These differences should be monitored during future model evaluation. Additional validation with a larger Tier-2 sample is recommended before using the model for automated customer-support decisions.