import os
import pandas as pd


def build_features(df):
    """
    Create machine-learning features from cleaned order data.
    """

    # Create a copy to protect the original DataFrame
    df = df.copy()

    # ------------------------------------------------
    # 1. Date-time features
    # ------------------------------------------------

    df["order_month"] = df["order_date"].dt.month

    df["order_dayofweek"] = df["order_date"].dt.dayofweek

    # Monday = 0, Sunday = 6
    df["is_weekend"] = df["order_dayofweek"].isin([5, 6])

    # ------------------------------------------------
    # 2. Derived features
    # ------------------------------------------------

    df["delay_min"] = (
        df["actual_delivery_min"] - df["promised_eta_min"]
    )

    df["delay_ratio"] = (
        df["delay_min"] / df["promised_eta_min"]
    )

    df["value_per_item"] = (
        df["order_value_inr"] / df["items_count"]
    )

    # ------------------------------------------------
    # 3. Distance band (Binning)
    # ------------------------------------------------

    bins = [0, 3, 6, 9, float("inf")]

    labels = [
        "Short",
        "Medium",
        "Long",
        "Very Long"
    ]

    df["distance_band"] = pd.cut(
        df["delivery_distance_km"],
        bins=bins,
        labels=labels,
        include_lowest=True
    )

    # ------------------------------------------------
    # 4. Ordinal encoding
    # ------------------------------------------------

    membership_mapping = {
        "Basic": 0,
        "Silver": 1,
        "Gold": 2
    }

    df["membership_level_code"] = (
        df["membership_level"].map(membership_mapping)
    )

    # ------------------------------------------------
    # 5. One-hot encoding
    # ------------------------------------------------

    categorical_columns = [
        "city_tier",
        "cuisine_category",
        "payment_mode",
        "weather"
    ]

    df = pd.get_dummies(
        df,
        columns=categorical_columns,
        dtype=int
    )

    # ------------------------------------------------
    # 6. Save the feature dataset
    # ------------------------------------------------

    os.makedirs("data/processed", exist_ok=True)

    df.to_csv(
        "data/processed/orders_features.csv",
        index=False
    )

    print("Feature engineering completed successfully!")

    print("Feature dataset shape:", df.shape)

    print("\nMissing values:")
    print(df.isnull().sum().sum())

    print("\nDistance bands:")
    print(df["distance_band"].value_counts())

    print("\nMembership encoding:")
    print(df["membership_level_code"].value_counts())

    return df