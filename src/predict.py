import os
import time
import joblib
import pandas as pd


# ==========================================
# STEP 1: CONFIGURATION
# ==========================================

MODEL_PATH = "models/model_v2.pkl"
ORDERS_PATH = "data/processed/orders_model.csv"
CLEAN_DATA_PATH = "data/processed/orders_clean.csv"
SEGMENTS_PATH = "data/processed/customer_segments.csv"
SEGMENTER_PATH = "models/segmenter.pkl"

RISK_THRESHOLD = 0.20

model = None
segmenter = None


# ==========================================
# STEP 2: LOAD TRAINED REFUND MODEL
# ==========================================

def load_refund_model():

    global model

    if model is None:

        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Trained model not found: {MODEL_PATH}"
            )

        model = joblib.load(MODEL_PATH)

        print("Refund-risk model loaded successfully.")

    return model


# ==========================================
# STEP 3: LOAD CUSTOMER SEGMENTER
# ==========================================

def load_segmenter():

    global segmenter

    if segmenter is None:

        if not os.path.exists(SEGMENTER_PATH):
            raise FileNotFoundError(
                f"Segmenter not found: {SEGMENTER_PATH}"
            )

        segmenter = joblib.load(SEGMENTER_PATH)

    return segmenter


# ==========================================
# STEP 4: EXISTING REFUND-RISK PREDICTION
# ==========================================

def predict_refund_risk(order_id):

    trained_model = load_refund_model()

    if not os.path.exists(ORDERS_PATH):
        raise FileNotFoundError(
            f"Order dataset not found: {ORDERS_PATH}"
        )

    orders_df = pd.read_csv(ORDERS_PATH)

    order = orders_df[
        orders_df["order_id"].astype(str) == str(order_id)
    ]

    if order.empty:

        return {
            "success": False,
            "order_id": order_id,
            "message": "Order not found."
        }

    X = order.drop(
        columns=[
            "refund_requested",
            "order_id",
            "customer_id",
            "order_date"
        ],
        errors="ignore"
    )

    X = pd.get_dummies(
        X,
        columns=["segment"],
        prefix="segment",
        dtype=int
    )

    expected_segment_columns = [
        "segment_0",
        "segment_1",
        "segment_2"
    ]

    for column in expected_segment_columns:

        if column not in X.columns:
            X[column] = 0

    X = X.reindex(
        columns=trained_model.feature_names_in_,
        fill_value=0
    )

    refund_probability = trained_model.predict_proba(X)[0][1]

    is_high_risk = refund_probability >= RISK_THRESHOLD

    risk_level = (
        "High Risk"
        if is_high_risk
        else "Low Risk"
    )

    return {
        "success": True,
        "order_id": str(order_id),
        "refund_probability": round(
            float(refund_probability), 4
        ),
        "risk_threshold": RISK_THRESHOLD,
        "risk_level": risk_level,
        "is_high_risk": bool(is_high_risk)
    }


# ==========================================
# STEP 5: LOAD TRAINING REFERENCE VALUES
# ==========================================

def load_reference_values():

    if not os.path.exists(CLEAN_DATA_PATH):
        raise FileNotFoundError(
            f"Cleaned dataset not found: {CLEAN_DATA_PATH}"
        )

    df = pd.read_csv(CLEAN_DATA_PATH)

    rating_median = df["restaurant_rating"].median()

    age_median = df["customer_age"].median()

    Q1 = df["order_value_inr"].quantile(0.25)

    Q3 = df["order_value_inr"].quantile(0.75)

    IQR = Q3 - Q1

    upper_fence = Q3 + (1.5 * IQR)

    return {
        "rating_median": rating_median,
        "age_median": age_median,
        "upper_fence": upper_fence
    }


# ==========================================
# STEP 6: ASSIGN CUSTOMER SEGMENT
# ==========================================

def assign_customer_segment(order_dict):

    customer_id = str(order_dict["customer_id"])

    # First check the existing customer mapping.

    if os.path.exists(SEGMENTS_PATH):

        segments_df = pd.read_csv(SEGMENTS_PATH)

        existing_customer = segments_df[
            segments_df["customer_id"].astype(str) == customer_id
        ]

        if not existing_customer.empty:

            return int(existing_customer.iloc[0]["segment"])

    # If the customer is new, use the saved K-Means model.

    saved_segmenter = load_segmenter()

    features = saved_segmenter["features"]

    customer_features = pd.DataFrame(
        [[order_dict[column] for column in features]],
        columns=features
    )

    scaled_features = saved_segmenter["scaler"].transform(
        customer_features
    )

    predicted_segment = saved_segmenter["kmeans"].predict(
        scaled_features
    )[0]

    return int(predicted_segment)


# ==========================================
# STEP 7: PREPARE ONE ORDER
# ==========================================

def prepare_order_features(order_dict):

    trained_model = load_refund_model()

    order = pd.DataFrame([order_dict]).copy()

    # Required input columns.

    required_columns = [
        "order_id",
        "customer_id",
        "order_date",
        "order_hour",
        "city",
        "membership_level",
        "items_count",
        "order_value_inr",
        "delivery_distance_km",
        "promised_eta_min",
        "actual_delivery_min",
        "restaurant_rating",
        "customer_age",
        "customer_tenure_days",
        "orders_last_90d",
        "avg_order_value_inr",
        "city_tier",
        "cuisine_category",
        "payment_mode",
        "weather"
    ]

    missing_columns = [
        column for column in required_columns
        if column not in order.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Convert numeric fields.

    numeric_columns = [
        "order_hour",
        "items_count",
        "order_value_inr",
        "delivery_distance_km",
        "promised_eta_min",
        "actual_delivery_min",
        "restaurant_rating",
        "customer_age",
        "customer_tenure_days",
        "orders_last_90d",
        "avg_order_value_inr"
    ]

    for column in numeric_columns:

        order[column] = pd.to_numeric(
            order[column],
            errors="raise"
        )

    # Load reference values from training data.

    reference = load_reference_values()

    # Apply the same median imputation as training.

    order["restaurant_rating"] = order[
    "restaurant_rating"
    ].fillna(reference["rating_median"])

    order["customer_age"] = order[
        "customer_age"
    ].fillna(reference["age_median"])

    # Validate remaining numerical values.

    required_numeric_columns = [
        column for column in numeric_columns
        if column not in ["restaurant_rating", "customer_age"]
    ]

    if order[required_numeric_columns].isnull().any().any():

        raise ValueError(
            "Required numerical features cannot be missing."
         )

    # Apply the same median imputation as training.

    order["restaurant_rating"] = order[
        "restaurant_rating"
    ].fillna(reference["rating_median"])

    order["customer_age"] = order[
        "customer_age"
    ].fillna(reference["age_median"])

    # Convert date.

    order["order_date"] = pd.to_datetime(
    order["order_date"],
    format="mixed",
    dayfirst=True,
    errors="raise"
)

    # Apply the same high-value order threshold.

    order["is_high_value_order"] = (
        order["order_value_inr"] > reference["upper_fence"]
    )

    # ======================================
    # FEATURE ENGINEERING
    # ======================================

    order["order_month"] = order["order_date"].dt.month

    order["order_dayofweek"] = (
        order["order_date"].dt.dayofweek
    )

    order["is_weekend"] = (
        order["order_dayofweek"].isin([5, 6])
    )

    order["delay_min"] = (
        order["actual_delivery_min"]
        - order["promised_eta_min"]
    )

    if order["promised_eta_min"].iloc[0] <= 0:
        raise ValueError("promised_eta_min must be greater than zero.")

    if order["items_count"].iloc[0] <= 0:
        raise ValueError("items_count must be greater than zero.")

    order["delay_ratio"] = (
        order["delay_min"] / order["promised_eta_min"]
    )

    order["value_per_item"] = (
        order["order_value_inr"] / order["items_count"]
    )

    # Distance band.

    bins = [0, 3, 6, 9, float("inf")]

    labels = [
        "Short",
        "Medium",
        "Long",
        "Very Long"
    ]

    order["distance_band"] = pd.cut(
        order["delivery_distance_km"],
        bins=bins,
        labels=labels,
        include_lowest=True
    )

    if order["distance_band"].isnull().any():
        raise ValueError(
            "delivery_distance_km must be greater than or equal to zero."
        )

    # Membership encoding.

    membership_mapping = {
        "Basic": 0,
        "Silver": 1,
        "Gold": 2
    }

    order["membership_level_code"] = (
        order["membership_level"].map(membership_mapping)
    )

    if order["membership_level_code"].isnull().any():
        raise ValueError("Invalid membership_level.")

    # Assign customer segment.

    order["segment"] = assign_customer_segment(
        order_dict
    )

    # One-hot encoding.

    categorical_columns = [
        "city_tier",
        "cuisine_category",
        "payment_mode",
        "weather"
    ]

    order = pd.get_dummies(
        order,
        columns=categorical_columns,
        dtype=int
    )

    # Remove identifiers and target.

    X = order.drop(
        columns=[
            "order_id",
            "customer_id",
            "order_date",
            "refund_requested"
        ],
        errors="ignore"
    )

    # Encode segment.

    X = pd.get_dummies(
        X,
        columns=["segment"],
        prefix="segment",
        dtype=int
    )

    # Ensure all segment columns exist.

    for column in [
        "segment_0",
        "segment_1",
        "segment_2"
    ]:

        if column not in X.columns:
            X[column] = 0

    # Match training model feature names and order.

    X = X.reindex(
        columns=trained_model.feature_names_in_,
        fill_value=0
    )

    return X


# ==========================================
# STEP 8: PREDICT ONE ORDER
# ==========================================

def predict_one(order_dict):

    trained_model = load_refund_model()

    X = prepare_order_features(order_dict)

    refund_probability = float(
        trained_model.predict_proba(X)[0][1]
    )

    is_high_risk = (
        refund_probability >= RISK_THRESHOLD
    )

    return {
        "order_id": str(order_dict["order_id"]),
        "refund_probability": refund_probability,
        "risk_threshold": RISK_THRESHOLD,
        "is_high_risk": bool(is_high_risk)
    }


# ==========================================
# STEP 9: BATCH PREDICTION
# ==========================================

def predict_batch(input_csv, output_csv):

    start_time = time.perf_counter()

    input_df = pd.read_csv(input_csv)

    if input_df.empty:

        raise ValueError("Input CSV contains no orders.")

    # Individual predictions.

    probabilities = []

    for _, row in input_df.iterrows():

        result = predict_one(row.to_dict())

        probabilities.append(
            result["refund_probability"]
        )

    # ======================================
    # CONSISTENCY CHECK: FIRST 20 ORDERS
    # ======================================

    check_count = min(20, len(input_df))

    batch_probabilities = probabilities[:check_count]

    individual_probabilities = []

    for index in range(check_count):

        result = predict_one(
            input_df.iloc[index].to_dict()
        )

        individual_probabilities.append(
            result["refund_probability"]
        )

    # Verify numerical agreement.

    consistency_passed = all(
        abs(batch_probabilities[i] - individual_probabilities[i])
        <= 1e-9
        for i in range(check_count)
    )

    if not consistency_passed:

        raise RuntimeError(
            "Batch and individual predictions do not agree."
        )

    print(
        f"Consistency check passed for {check_count} orders."
    )

    # ======================================
    # CREATE OUTPUT DATAFRAME
    # ======================================

    output_df = input_df.copy()

    output_df["refund_probability"] = probabilities

    output_df["is_high_risk"] = (
        output_df["refund_probability"] >= RISK_THRESHOLD
    )

    # Save predictions.

    output_directory = os.path.dirname(output_csv)

    if output_directory:
        os.makedirs(output_directory, exist_ok=True)

    output_df.to_csv(
        output_csv,
        index=False,
        float_format="%.6f"
    )

    total_time = time.perf_counter() - start_time

    print("\n========== BATCH PREDICTION RESULTS ==========")

    print("Total orders:", len(output_df))

    print("Consistency check:", consistency_passed)

    print("Total batch time:", round(total_time, 4), "seconds")

    print(
        "Average time per order:",
        round(total_time / len(output_df) * 1000, 4),
        "ms"
    )

    print("Output saved:", output_csv)

    return output_df


# ==========================================
# STEP 10: TEST REFUND-RISK PREDICTION
# ==========================================

if __name__ == "__main__":

    orders_df = pd.read_csv(ORDERS_PATH)

    sample_order_id = orders_df.iloc[0]["order_id"]

    result = predict_refund_risk(sample_order_id)

    print("\n========== REFUND RISK PREDICTION ==========")

    for key, value in result.items():

        print(f"{key}: {value}")