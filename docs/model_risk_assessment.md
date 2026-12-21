# Model Risk and Limitations Assessment — Part B

## 1. Objective

This document identifies the principal risks, limitations and operational considerations associated with the refund-risk prediction model developed in Part B.

The selected champion model is Tuned XGBoost, which achieved the highest cross-validation Average Precision among the evaluated tuned models.

The objective is to support responsible interpretation and future deployment decisions.

## 2. Model Performance Risks

The champion XGBoost model achieved:

| Metric | Value |
|---|---:|
| Cross-validation Average Precision | 0.4004 |
| Test Precision | 0.9444 |
| Test Recall at 0.5 | 0.2000 |
| Test F1 at 0.5 | 0.3301 |
| Test ROC-AUC | 0.7751 |

The model demonstrates useful discrimination ability but does not identify every actual refund request.

Its performance should therefore not be interpreted as a guarantee that a predicted order will or will not result in a refund.

## 3. Class Imbalance Risk

Only 10.675% of orders in the dataset have a refund request.

This imbalance creates a risk that accuracy alone may provide a misleading picture of model performance.

To address this issue:

- Average Precision was used during hyperparameter tuning.
- Precision, recall, F1 and ROC-AUC were examined.
- A business-cost-based decision threshold was evaluated.

Future model evaluation should continue to monitor minority-class performance rather than relying only on overall accuracy.

## 4. Decision Threshold Risk

The selected threshold is 0.20.

The business-cost assumptions were:

- False Positive: ₹15.
- False Negative: ₹120.

At the selected threshold, the total estimated business cost was ₹6,750 on the held-out test dataset.

These cost values are project assumptions rather than verified operational costs.

Actual business deployment would require validating these assumptions with operational and financial data.

## 5. Fairness Risk

The fairness analysis identified differences between Metro and Tier-2 city groups.

| Metric | Metro | Tier-2 |
|---|---:|---:|
| Risk Share | 12.46% | 19.88% |
| Recall | 43.28% | 50.00% |
| Precision | 36.71% | 27.27% |

The Tier-2 group contains only 18 actual refund cases.

Consequently, its fairness metrics may be less stable.

These findings should be treated as exploratory. A larger and independently evaluated dataset is necessary before drawing stronger conclusions about group-level fairness.

## 6. Data Quality and Representativeness Risks

The model was developed using synthetic food-delivery order data.

Although the dataset represents several operational characteristics, it may not capture all patterns found in real customer transactions.

Potential limitations include:

- Synthetic customer behaviour.
- Limited representation of real-world delivery scenarios.
- Potential differences between simulated and operational refund patterns.
- Changes in customer behaviour and delivery operations over time.

The model should not be assumed to generalize directly to real production transactions.

## 7. Feature Interpretation Risks

Feature-importance analysis identified delivery-related variables as important predictive signals.

In particular:

- `delay_ratio`
- `delay_min`
- `actual_delivery_min`
- `restaurant_rating`

Feature importance describes predictive contribution within the evaluated model.

It does not establish that changing a feature will directly cause a change in refund probability.

Operational decisions should not rely on feature importance as evidence of causation.

## 8. Recommended Human Oversight

The model should be used as a decision-support component rather than an autonomous refund-approval system.

Recommended safeguards include:

1. Human review of high-risk predictions.
2. Verification of actual order and delivery information.
3. Independent assessment of refund eligibility against policy.
4. Monitoring of false positives and false negatives.
5. Review of group-level prediction differences.
6. Escalation of uncertain cases to customer-support personnel.

A high-risk prediction should not automatically result in a refund denial or approval.

## 9. Future Improvements

The following improvements are recommended before production deployment:

- Evaluate the model using real, representative and appropriately governed transaction data.
- Validate the decision threshold on an independent validation dataset.
- Increase the number of observations available for smaller city groups.
- Monitor precision, recall and Average Precision over time.
- Reassess business-cost assumptions using actual operational costs.
- Investigate data drift and changes in refund-request patterns.
- Establish a documented model retraining and approval process.

## 10. Conclusion

The Tuned XGBoost model provides a useful foundation for identifying potentially high-risk orders.

However, class imbalance, synthetic training data, threshold assumptions and group-level performance differences introduce important limitations.

Responsible deployment requires independent validation, continuous monitoring and human oversight.