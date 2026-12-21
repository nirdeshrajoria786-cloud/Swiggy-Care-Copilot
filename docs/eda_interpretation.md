# Exploratory Data Analysis Interpretation — Part A

## 1. Objective

The objective of this analysis is to identify important patterns, distributions and relationships in the synthetic food-delivery order dataset.

The analysis focuses on order values, delivery performance, customer behaviour, outliers and refund-request patterns.

## 2. Order Value Distribution

The order value distribution is strongly right-skewed.

- Minimum order value: ₹95
- Median order value: ₹312
- Maximum order value: ₹8,874
- Skewness: 12.342

The mean is likely to be substantially influenced by unusually expensive orders.

The median is therefore a useful measure of typical order value.

The presence of high-value transactions also supports retaining outliers and identifying them through an additional Boolean feature rather than automatically deleting them.

## 3. Delivery Performance

Actual delivery time has a positive skewness of 2.62939.

Its five-number summary shows:

- Minimum: 13 minutes
- Median: 49 minutes
- Maximum: 290 minutes

The distribution indicates that most delivery times are considerably lower than the maximum observed delivery time.

The relationship between actual delivery time and refund requests has a positive correlation of approximately 0.3343.

This suggests that longer delivery times are associated with a higher tendency to request refunds in this dataset.

However, correlation does not establish causation.

## 4. Restaurant Ratings

Restaurant ratings have a relatively small negative skewness of -0.138545.

The correlation between restaurant rating and refund requests is approximately -0.1204.

This indicates a weak negative association: lower restaurant ratings tend to be associated with slightly higher refund-request values.

Restaurant ratings may therefore provide useful information during refund-risk modelling.

## 5. Outlier Analysis

The IQR analysis identified outliers in several numerical variables.

| Feature | Outlier Count |
|---|---:|
| order_value_inr | 421 |
| delivery_distance_km | 106 |
| actual_delivery_min | 108 |
| restaurant_rating | 13 |

Order value has the highest number of IQR-based outliers.

These observations may represent genuine unusual transactions or delivery experiences.

They were retained rather than deleted to preserve potentially useful business information.

## 6. Refund Rates Across Categories

### 6.1 City Tier

| City Tier | Refund Rate |
|---|---:|
| Metro | 10.06% |
| Tier-2 | 13.13% |

The observed refund rate is higher in Tier-2 cities than in Metro cities.

This difference may warrant further investigation during model evaluation.

### 6.2 Payment Mode

| Payment Mode | Refund Rate |
|---|---:|
| Card | 10.95% |
| Cash on Delivery | 12.07% |
| UPI | 10.01% |
| Wallet | 11.48% |

Cash on Delivery has the highest observed refund rate among the listed payment methods, while UPI has the lowest.

These differences are descriptive and should not be interpreted as evidence that payment method causes refund requests.

### 6.3 Weather

| Weather | Refund Rate |
|---|---:|
| Clear | 9.79% |
| Rain | 14.47% |

Orders associated with rainy weather have a higher observed refund rate than orders associated with clear weather.

Weather conditions may be relevant when analysing delivery performance and refund risk.

## 7. Correlation Analysis

The strongest positive correlation with refund requests among the examined numerical features is actual delivery time, at approximately 0.3343.

Restaurant rating has the strongest negative correlation, at approximately -0.1204.

Other numerical variables have comparatively weak linear correlations with the target.

However, weak individual correlations do not necessarily mean that a feature is useless. Machine-learning models can identify nonlinear relationships and interactions between multiple features.

## 8. Key Findings

The EDA produced the following observations:

1. Order value is strongly right-skewed and contains unusually expensive transactions.
2. Actual delivery time has a positive association with refund requests.
3. Restaurant rating has a weak negative association with refund requests.
4. Tier-2 cities have a higher observed refund rate than Metro cities.
5. Rainy-weather orders have a higher observed refund rate than clear-weather orders.
6. Several numerical features contain IQR-based outliers that should be investigated rather than automatically removed.

## 9. Implications for Subsequent Modelling

The findings support the feature-engineering and modelling decisions made in subsequent project stages.

Delivery delay features can help capture delivery-performance information.

Customer behaviour, order value, restaurant ratings and categorical variables may provide additional predictive information.

The observed differences across city tiers also motivate fairness analysis during refund-risk model evaluation.

These findings are exploratory and do not establish causal relationships.