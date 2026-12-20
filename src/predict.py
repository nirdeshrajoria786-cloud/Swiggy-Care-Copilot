import os
import joblib
import pandas as pd


# ==========================================
# STEP 1: CONFIGURATION
# ==========================================

MODEL_PATH = "models/model_v2.pkl"

ORDERS_PATH = "data/processed/orders_model.csv"

RISK_THRESHOLD = 0.20

model = None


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
# STEP 3: PREDICT REFUND RISK
# ==========================================

def predict_refund_risk(order_id):

    # Load trained model
    trained_model = load_refund_model()

    # Load order dataset
    if not os.path.exists(ORDERS_PATH):
        raise FileNotFoundError(
            f"Order dataset not found: {ORDERS_PATH}"
        )

    orders_df = pd.read_csv(ORDERS_PATH)

    # Find requested order
    order = orders_df[
        orders_df["order_id"].astype(str) == str(order_id)
    ]

    if order.empty:

        return {
            "success": False,
            "order_id": order_id,
            "message": "Order not found."
        }

    # ==========================================
    # PREPARE INPUT FEATURES
    # ==========================================

    # Remove target and identifier columns
    X = order.drop(
        columns=[
            "refund_requested",
            "order_id",
            "customer_id",
            "order_date"
        ],
        errors="ignore"
)

    # Convert segment into one-hot encoded columns
    X = pd.get_dummies(
        X,
        columns=["segment"],
        prefix="segment",
        dtype=int
    )

    # Ensure all three segment columns exist
    expected_segment_columns = [
        "segment_0",
        "segment_1",
        "segment_2"
    ]

    for column in expected_segment_columns:

        if column not in X.columns:
            X[column] = 0

    # Maintain the exact feature order expected by the model
    X = X.reindex(
        columns=trained_model.feature_names_in_,
         fill_value=0
    )

    # Generate refund probability
    refund_probability = trained_model.predict_proba(X)[0][1]

    # Apply selected risk threshold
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
# STEP 4: TEST REFUND-RISK PREDICTION
# ==========================================

if __name__ == "__main__":

    orders_df = pd.read_csv(ORDERS_PATH)

    sample_order_id = orders_df.iloc[0]["order_id"]

    result = predict_refund_risk(sample_order_id)

    print("\n========== REFUND RISK PREDICTION ==========")

    for key, value in result.items():

        print(f"{key}: {value}")