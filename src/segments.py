
import os
import pandas as pd
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans


def build_customer_segments(orders_df, n_clusters=3):

    # Step 1: Create customer-level dataset
    customer_df = (
        orders_df.groupby("customer_id", as_index=False)
        .agg({
            "orders_last_90d": "first",
            "avg_order_value_inr": "first",
            "customer_tenure_days": "first"
        })
    )

    print("Customer-level dataset shape:", customer_df.shape)

    # Step 2: Select clustering features
    features = [
        "orders_last_90d",
        "avg_order_value_inr",
        "customer_tenure_days"
    ]

    X = customer_df[features]

    # Step 3: Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Step 4: Train final K-Means model
    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=42,
        n_init=10
    )

    customer_df["segment"] = kmeans.fit_predict(X_scaled)

    # Assign business names to customer segments
    segment_names = {
        0: "New / Occasional Customers",
        1: "Loyal / Frequent Customers",
        2: "High-Value Customers"
    }

    customer_df["segment_name"] = (
        customer_df["segment"].map(segment_names)
    )

    # Step 5: Create customer-to-segment mapping
    customer_segments = customer_df[
        ["customer_id", "segment"]
    ]

    # Step 6: Join segments with order-level dataset
    orders_model = orders_df.merge(
        customer_segments,
        on="customer_id",
        how="left"
    )

    # Step 7: Create segment profiles
    customer_profile = (
        customer_df.groupby("segment")
        .agg(
            number_of_customers=("customer_id", "nunique"),
            avg_orders_last_90d=("orders_last_90d", "mean"),
            avg_order_value_inr=("avg_order_value_inr", "mean"),
            avg_customer_tenure_days=("customer_tenure_days", "mean")
        )
    )

    refund_rates = (
        orders_model.groupby("segment")["refund_requested"]
        .mean()
        .rename("refund_rate")
    )

    segment_profile = customer_profile.join(refund_rates)
    segment_profile["segment_name"] = (
    segment_profile.index.map(segment_names)
)


    # Step 8: Save output files
    os.makedirs("data/processed", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    orders_model.to_csv(
        "data/processed/orders_model.csv",
        index=False
    )

    customer_segments.to_csv(
        "data/processed/customer_segments.csv",
        index=False
    )

    segment_profile.to_csv(
        "data/processed/segment_profiles.csv"
    )

    # Step 9: Save scaler and trained model
    joblib.dump(
        {
            "scaler": scaler,
            "kmeans": kmeans,
            "features": features
        },
        "models/segmenter.pkl"
    )

    # Step 10: Display results
    print("\nFinal Customer Segment Profiles:")
    print(segment_profile.round(3).to_string())

    print("\nOutput files saved successfully!")
    print("1. data/processed/orders_model.csv")
    print("2. data/processed/customer_segments.csv")
    print("3. data/processed/segment_profiles.csv")
    print("4. models/segmenter.pkl")

    return orders_model, customer_segments, segment_profile