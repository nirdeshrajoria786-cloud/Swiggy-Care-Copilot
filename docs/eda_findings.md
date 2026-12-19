# Exploratory Data Analysis – Part A


Dataset: `data/raw/orders.csv`


## 1. Five-number Summary


|     |   order_value_inr |   delivery_distance_km |   actual_delivery_min |   restaurant_rating |
|:----|------------------:|-----------------------:|----------------------:|--------------------:|
| min |             95    |                    0.4 |                    13 |                 2.5 |
| 25% |            244.75 |                    2.4 |                    39 |                 3.7 |
| 50% |            312    |                    3.7 |                    49 |                 4.1 |
| 75% |            430    |                    5.4 |                    59 |                 4.4 |
| max |           8874    |                   14   |                   290 |                 5   |


## 2. Skewness Analysis


|                      |   Skewness |
|:---------------------|-----------:|
| order_value_inr      |  12.342    |
| actual_delivery_min  |   2.62939  |
| delivery_distance_km |   1.05935  |
| restaurant_rating    |  -0.138545 |


The most skewed column is **order_value_inr**, with a skewness value of **12.3420**.

Its positive skewness indicates a longer right tail.


## 3. Outlier Analysis (1.5 × IQR Rule)


| Column               |     Q1 |    Q3 |    IQR |   Lower Fence |   Upper Fence |   Outlier Count |
|:---------------------|-------:|------:|-------:|--------------:|--------------:|----------------:|
| order_value_inr      | 244.75 | 430   | 185.25 |        -33.12 |        707.88 |             421 |
| delivery_distance_km |   2.4  |   5.4 |   3    |         -2.1  |          9.9  |             106 |
| actual_delivery_min  |  39    |  59   |  20    |          9    |         89    |             108 |
| restaurant_rating    |   3.7  |   4.4 |   0.7  |          2.65 |          5.45 |              13 |


## 4. Correlation with Refund Requested


|                      |   Correlation |
|:---------------------|--------------:|
| actual_delivery_min  |    0.334324   |
| restaurant_rating    |   -0.120365   |
| order_hour           |    0.0769163  |
| items_count          |    0.0511569  |
| orders_last_90d      |   -0.03367    |
| avg_order_value_inr  |    0.0333707  |
| delivery_distance_km |    0.0197072  |
| promised_eta_min     |    0.0170142  |
| customer_tenure_days |   -0.0153894  |
| customer_age         |   -0.00618309 |
| order_value_inr      |    0.00040502 |


## 5. Refund Rates by Category



### Refund Rate by city_tier


| city_tier   |   Refund Rate (%) |
|:------------|------------------:|
| Metro       |             10.06 |
| Tier-2      |             13.13 |


### Refund Rate by payment_mode


| payment_mode     |   Refund Rate (%) |
|:-----------------|------------------:|
| Card             |             10.95 |
| Cash on Delivery |             12.07 |
| UPI              |             10.01 |
| Wallet           |             11.48 |


### Refund Rate by weather


| weather   |   Refund Rate (%) |
|:----------|------------------:|
| Clear     |              9.79 |
| Rain      |             14.47 |