import pandas as pd
import json

# Load cleaned order data
df = pd.read_csv("data/processed/orders_clean.csv")

# Select the first order
sample = df.iloc[0].to_dict()

# Convert date and NumPy values into JSON-compatible values
sample["order_date"] = str(sample["order_date"])

for key, value in sample.items():
    if pd.isna(value):
        sample[key] = None
    elif hasattr(value, "item"):
        sample[key] = value.item()

print("========== API REQUEST SAMPLE ==========")
print(json.dumps(sample, indent=4, default=str))