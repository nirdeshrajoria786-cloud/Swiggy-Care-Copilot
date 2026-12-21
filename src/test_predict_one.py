import pandas as pd

from predict import predict_one


# Load an existing cleaned order
orders_df = pd.read_csv(
    "data/processed/orders_clean.csv"
)

# Select the first order
sample_order = orders_df.iloc[0].to_dict()

# Generate prediction
result = predict_one(sample_order)


print("\n========== SINGLE ORDER PREDICTION ==========")

for key, value in result.items():

    print(f"{key}: {value}")