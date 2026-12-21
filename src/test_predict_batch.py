from predict import predict_batch


# Input dataset
input_csv = "data/processed/orders_clean.csv"

# Output dataset
output_csv = "data/processed/refund_predictions.csv"


print("\n========== BATCH REFUND PREDICTION ==========")

results = predict_batch(
    input_csv=input_csv,
    output_csv=output_csv
)

print("\nFirst 5 predictions:")

print(
    results[
        [
            "order_id",
            "refund_probability",
            "is_high_risk"
        ]
    ].head()
)

print("\nTotal predictions:", len(results))

print("\nBatch prediction completed successfully!")