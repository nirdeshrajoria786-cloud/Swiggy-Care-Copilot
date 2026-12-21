import sys
from pathlib import Path
from typing import Optional

from fastapi import FastAPI
from pydantic import BaseModel, Field, ConfigDict


# --------------------------------------------------
# IMPORT PROJECT MODULES
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_PATH = PROJECT_ROOT / "src"

sys.path.insert(0, str(SRC_PATH))

from predict import predict_one, RISK_THRESHOLD
from text import classify_ticket
from agent import SwiggyCareAgent


# --------------------------------------------------
# FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="Swiggy Care Copilot API",
    description="Refund risk prediction, ticket classification and policy assistance.",
    version="1.0.0"
)


# --------------------------------------------------
# SESSION MEMORY
# --------------------------------------------------

# One agent (and its ConversationMemory) per session.
# This keeps separate conversations isolated.

session_agents = {}


def get_session_agent(session_id: str):

    if session_id not in session_agents:
        session_agents[session_id] = SwiggyCareAgent(session_id)

    return session_agents[session_id]


# --------------------------------------------------
# PYDANTIC INPUT MODELS
# --------------------------------------------------

class OrderInput(BaseModel):

    model_config = ConfigDict(extra="forbid")

    order_id: str = Field(min_length=1)
    customer_id: str = Field(min_length=1)

    order_date: str

    order_hour: int = Field(ge=0, le=23)
    city: str
    membership_level: str

    items_count: int = Field(gt=0)
    order_value_inr: float = Field(gt=0)

    delivery_distance_km: float = Field(ge=0)
    promised_eta_min: float = Field(gt=0)
    actual_delivery_min: float = Field(ge=0)

    restaurant_rating: Optional[float] = Field(default=None)
    customer_age: Optional[float] = Field(default=None)

    customer_tenure_days: float = Field(ge=0)
    orders_last_90d: float = Field(ge=0)
    avg_order_value_inr: float = Field(ge=0)

    city_tier: str
    cuisine_category: str
    payment_mode: str
    weather: str


class TicketInput(BaseModel):

    model_config = ConfigDict(extra="forbid")

    ticket_text: str = Field(min_length=3)


class AskInput(BaseModel):

    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1)
    session_id: str = Field(min_length=1)


# --------------------------------------------------
# HELPER: EXTRACT ANSWER FROM AGENT RESULT
# --------------------------------------------------

def extract_answer(agent_response):

    result = agent_response.get("result", {})

    if isinstance(result, dict):

        if "answer" in result:
            return result["answer"]

        if "message" in result:
            return result["message"]

    return result


# --------------------------------------------------
# ENDPOINT 1: HEALTH CHECK
# --------------------------------------------------

@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "model_version": "model_v2"
    }


# --------------------------------------------------
# ENDPOINT 2: REFUND RISK PREDICTION
# --------------------------------------------------

@app.post("/predict-risk")
def predict_refund_risk_api(order: OrderInput):

    order_dict = order.model_dump()

    prediction = predict_one(order_dict)

    return {
        "order_id": prediction["order_id"],
        "refund_probability": prediction["refund_probability"],
        "risk_threshold": RISK_THRESHOLD,
        "is_high_risk": prediction["is_high_risk"]
    }


# --------------------------------------------------
# ENDPOINT 3: TICKET CLASSIFICATION
# --------------------------------------------------

@app.post("/triage")
def triage_ticket(ticket: TicketInput):

    category, confidence = classify_ticket(ticket.ticket_text)

    return {
        "ticket_text": ticket.ticket_text,
        "predicted_category": category,
        "confidence": float(confidence)
    }


# --------------------------------------------------
# ENDPOINT 4: POLICY ASSISTANT
# --------------------------------------------------

@app.post("/ask")
def ask_policy(question: AskInput):

    agent = get_session_agent(question.session_id)

    agent_response = agent.process_message(question.message)

    answer = extract_answer(agent_response)

    trace = {
        "selected_tool": agent_response.get("selected_tool"),
        "result": agent_response.get("result")
    }

    return {
        "session_id": question.session_id,
        "answer": answer,
        "trace": trace
    }