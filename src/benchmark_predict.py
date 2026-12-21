import time
import pandas as pd
from predict import predict_one

orders_df = pd.read_csv("data/processed/orders_clean.csv")

sample_orders = orders_df.head(100)

print("\n========== REAL-TIME PREDICTION BENCHMARK ==========")

# Step 1: Warm-up prediction (not included in benchmark)
warmup_order = sample_orders.iloc[0].to_dict()
predict_one(warmup_order)

print("Warm-up prediction completed.")

# Step 2: Measure 100 predictions
prediction_times = []

for _, row in sample_orders.iterrows():

    order_dict = row.to_dict()

    start_time = time.perf_counter()

    predict_one(order_dict)

    end_time = time.perf_counter()

    execution_time = (end_time - start_time) * 1000

    prediction_times.append(execution_time)

# Step 3: Calculate performance metrics
average_time = sum(prediction_times) / len(prediction_times)
total_time = sum(prediction_times)

print("\nTotal predictions:", len(prediction_times))
print("Total execution time:", round(total_time, 4), "ms")
print("Average prediction time:", round(average_time, 4), "ms")
print("Minimum prediction time:", round(min(prediction_times), 4), "ms")
print("Maximum prediction time:", round(max(prediction_times), 4), "ms")

# Step 4: Save per-order benchmark results
benchmark_df = pd.DataFrame({
    "order_id": sample_orders["order_id"].values,
    "prediction_time_ms": prediction_times
})

benchmark_df.to_csv(
    "data/processed/prediction_benchmark.csv",
    index=False
)

print("\nBenchmark results saved successfully.")