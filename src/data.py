import os
import pandas as pd


def clean_orders(df):
    """
    Clean the raw orders dataset.

    Operations:
    1. Remove exact duplicate rows.
    2. Convert order_date into datetime.
    3. Impute missing restaurant_rating and customer_age.
    4. Flag high-value orders using the IQR method.
    5. Save the cleaned dataset.
    """

    # Create a copy to protect the original DataFrame
    df = df.copy()

    # Step 1: Remove exact duplicate rows
    df = df.drop_duplicates(keep="first")

    # Step 2: Convert order_date into datetime
    df["order_date"] = pd.to_datetime(
        df["order_date"],
        format="%d-%m-%Y"
    )

    # Step 3: Fill missing restaurant ratings with median
    rating_median = df["restaurant_rating"].median()

    df["restaurant_rating"] = df["restaurant_rating"].fillna(
        rating_median
    )

    # Step 4: Fill missing customer ages with median
    age_median = df["customer_age"].median()

    df["customer_age"] = df["customer_age"].fillna(
        age_median
    )

    # Step 5: Identify high-value orders using IQR

    Q1 = df["order_value_inr"].quantile(0.25)
    Q3 = df["order_value_inr"].quantile(0.75)

    IQR = Q3 - Q1

    upper_fence = Q3 + (1.5 * IQR)

    df["is_high_value_order"] = (
        df["order_value_inr"] > upper_fence
    )

    # Step 6: Validate the cleaned dataset

    assert len(df) == 4000, "Expected exactly 4000 rows"

    assert df.isnull().sum().sum() == 0, "Missing values found"

    assert df["order_id"].is_unique, "Duplicate order IDs found"

    # Step 7: Save cleaned dataset

    os.makedirs("data/processed", exist_ok=True)

    df.to_csv(
        "data/processed/orders_clean.csv",
        index=False
    )

    print("Data cleaning completed successfully!")

    print("Cleaned dataset shape:", df.shape)

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicate order IDs:", df["order_id"].duplicated().sum())

    print("\nHigh-value orders:", df["is_high_value_order"].sum())

    print("\nMedian restaurant rating:", rating_median)

    print("Median customer age:", age_median)

    print("\nUpper IQR fence:", upper_fence)

    return df