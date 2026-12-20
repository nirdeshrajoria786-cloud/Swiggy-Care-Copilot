import pandas as pd

from predict import predict_refund_risk
from predict_text import predict_ticket_category
from rag import retrieve
from llm import answer


# ==========================================
# STEP 1: ORDER LOOKUP
# ==========================================

ORDERS_PATH = "data/processed/orders_model.csv"


def lookup_order(order_id):

    orders_df = pd.read_csv(ORDERS_PATH)

    order = orders_df[
        orders_df["order_id"].astype(str) == str(order_id)
    ]

    if order.empty:

        return {
            "success": False,
            "message": f"Order {order_id} not found."
        }

    order_data = order.iloc[0].to_dict()

    return {
        "success": True,
        "order_id": str(order_id),
        "order_details": order_data
    }


# ==========================================
# STEP 2: REFUND-RISK PREDICTION TOOL
# ==========================================

def refund_risk_tool(order_id):

    result = predict_refund_risk(order_id)

    return result


# ==========================================
# STEP 3: TICKET CLASSIFICATION TOOL
# ==========================================

def ticket_classification_tool(ticket_text):

    prediction = predict_ticket_category(ticket_text)

    return {
        "success": True,
        "ticket_text": ticket_text,
        "predicted_category": prediction["category"],
        "confidence": prediction["confidence"]
    }


# ==========================================
# STEP 4: POLICY RETRIEVAL TOOL
# ==========================================

def policy_retrieval_tool(query, k=3):

    results = retrieve(query, k=k)

    return {
        "success": bool(results),
        "query": query,
        "results": results
    }


# ==========================================
# STEP 5: POLICY ANSWERING TOOL
# ==========================================

def policy_answer_tool(query):

    result = answer(query)

    return {
        "success": True,
        "query": query,
        "answer": result["answer"],
        "policy_id": result["policy_id"],
        "similarity_score": result["top_score"]
    }


# ==========================================
# STEP 6: TEST ALL TOOLS
# ==========================================

if __name__ == "__main__":

    sample_order_id = "ORD001627"

    sample_ticket = (
        "My food delivery is two hours late. "
        "Please help me."
    )

    sample_policy_question = (
        "My food arrived one hour late. "
        "Do I get compensation?"
    )

    print("\n========== ORDER LOOKUP ==========")

    print(lookup_order(sample_order_id))

    print("\n========== REFUND RISK ==========")

    print(refund_risk_tool(sample_order_id))

    print("\n========== TICKET CLASSIFICATION ==========")

    print(ticket_classification_tool(sample_ticket))

    print("\n========== POLICY RETRIEVAL ==========")

    print(policy_retrieval_tool(sample_policy_question))

    print("\n========== POLICY ANSWER ==========")

    print(policy_answer_tool(sample_policy_question))