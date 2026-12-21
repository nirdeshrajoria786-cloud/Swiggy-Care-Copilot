import json
import time
import csv
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

BASE_URL = "http://127.0.0.1:8000"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ORDERS_PATH = PROJECT_ROOT / "data/processed/orders_clean.csv"
LOG_PATH = PROJECT_ROOT / "docs/api_log.md"

# Fields required by the prediction API
ORDER_FIELDS = [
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


def load_sample_orders():
    """Load three real orders from the cleaned dataset."""

    with open(ORDERS_PATH, "r", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        rows = list(reader)[:3]

    if len(rows) < 3:
        raise ValueError("At least three orders are required.")

    samples = []

    numeric_fields = {
        "order_hour", "items_count", "order_value_inr",
        "delivery_distance_km", "promised_eta_min",
        "actual_delivery_min", "restaurant_rating",
        "customer_age", "customer_tenure_days",
        "orders_last_90d", "avg_order_value_inr"
    }

    for row in rows:
        sample = {}

        for field in ORDER_FIELDS:
            value = row.get(field)

            if value is None or value.strip() == "":
                sample[field] = None

            elif field in numeric_fields:
                number = float(value)

                if number.is_integer():
                    number = int(number)

                sample[field] = number

            else:
                sample[field] = value

        samples.append(sample)

    return samples


def send_request(endpoint, payload):
    """Send an HTTP POST request and measure response time."""

    url = BASE_URL + endpoint

    body = json.dumps(payload).encode("utf-8")

    request = Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    start_time = time.perf_counter()

    try:
        with urlopen(request, timeout=120) as response:
            status_code = response.status
            response_body = json.loads(
                response.read().decode("utf-8")
            )

    except HTTPError as error:
        status_code = error.code

        try:
            response_body = json.loads(
                error.read().decode("utf-8")
            )
        except Exception:
            response_body = {"error": str(error)}

    except (URLError, TimeoutError) as error:
        status_code = "CONNECTION_ERROR"
        response_body = {"error": str(error)}

    response_time = (time.perf_counter() - start_time) * 1000

    return {
        "endpoint": endpoint,
        "request": payload,
        "status": status_code,
        "response": response_body,
        "response_time_ms": round(response_time, 3)
    }


def main():

    print("\n========== API LOG COLLECTION ==========")

    sample_orders = load_sample_orders()

    results = []

    # ----------------------------------
    # 1. REFUND RISK PREDICTION
    # ----------------------------------

    print("\nTesting /predict-risk")

    for order in sample_orders:
        result = send_request("/predict-risk", order)
        results.append(result)

        print(
            f"Order {order['order_id']}: "
            f"HTTP {result['status']} | "
            f"{result['response_time_ms']} ms"
        )

    # Invalid prediction request
    invalid_order = sample_orders[0].copy()
    invalid_order["items_count"] = 0

    result = send_request("/predict-risk", invalid_order)
    results.append(result)

    print("Invalid prediction:", result["status"])

    # ----------------------------------
    # 2. TICKET CLASSIFICATION
    # ----------------------------------

    print("\nTesting /triage")

    ticket_requests = [
        {"ticket_text": "My food arrived cold and spilled."},
        {"ticket_text": "My order is very late."},
        {"ticket_text": "Payment was deducted but my order failed."}
    ]

    for ticket in ticket_requests:
        result = send_request("/triage", ticket)
        results.append(result)

        print(
            f"Ticket: {ticket['ticket_text']} | "
            f"HTTP {result['status']} | "
            f"{result['response_time_ms']} ms"
        )

    # Invalid ticket
    result = send_request(
        "/triage",
        {"ticket_text": "Hi"}
    )

    results.append(result)
    print("Invalid ticket:", result["status"])

    # ----------------------------------
    # 3. POLICY ASSISTANT
    # ----------------------------------

    print("\nTesting /ask")

    questions = [
        "What compensation is available for late delivery?",
        "What should I do if my food arrives cold?",
        "What happens if I receive the wrong item?"
    ]

    for index, message in enumerate(questions, start=1):

        payload = {
            "message": message,
            "session_id": f"api-log-session-{index}"
        }

        result = send_request("/ask", payload)
        results.append(result)

        print(
            f"Question {index}: HTTP {result['status']} | "
            f"{result['response_time_ms']} ms"
        )

    # Invalid question
    result = send_request(
        "/ask",
        {
            "message": "",
            "session_id": "api-invalid-log"
        }
    )

    results.append(result)
    print("Invalid question:", result["status"])

    # ----------------------------------
    # 4. GENERATE MARKDOWN DOCUMENTATION
    # ----------------------------------

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(LOG_PATH, "w", encoding="utf-8") as file:

        file.write("# Swiggy Care Copilot - API Testing Log\n\n")

        file.write("## Server Configuration\n\n")

        file.write("Server start command:\n\n")
        file.write("```powershell\n")
        file.write(
            "python -m uvicorn app:app --reload\n"
        )
        file.write("```\n\n")

        file.write(
            "Base URL: `http://127.0.0.1:8000`\n\n"
        )

        file.write("## Testing Summary\n\n")

        file.write(
            "| Endpoint | Valid Requests | Invalid Requests |\n"
        )
        file.write("|---|---:|---:|\n")

        file.write("| POST /predict-risk | 3 | 1 |\n")
        file.write("| POST /triage | 3 | 1 |\n")
        file.write("| POST /ask | 3 | 1 |\n\n")

        for endpoint in [
            "/predict-risk",
            "/triage",
            "/ask"
        ]:

            file.write(f"## {endpoint}\n\n")

            endpoint_results = [
                item for item in results
                if item["endpoint"] == endpoint
            ]

            for index, item in enumerate(
                endpoint_results, start=1
            ):

                file.write(f"### Request {index}\n\n")

                file.write(
                    f"**HTTP Status:** "
                    f"{item['status']}\n\n"
                )

                file.write(
                    f"**Response Time:** "
                    f"{item['response_time_ms']} ms\n\n"
                )

                file.write("**Request JSON:**\n\n")
                file.write("```json\n")

                file.write(
                    json.dumps(
                        item["request"],
                        indent=4,
                        ensure_ascii=False
                    )
                )

                file.write("\n```\n\n")

                file.write("**Response JSON:**\n\n")
                file.write("```json\n")

                file.write(
                    json.dumps(
                        item["response"],
                        indent=4,
                        ensure_ascii=False
                    )
                )

                file.write("\n```\n\n")

    print("\n========== COMPLETED ==========")

    print("Total requests:", len(results))
    print("Documentation saved:", LOG_PATH)

    successful = sum(
        1 for item in results
        if item["status"] == 200
    )

    print("HTTP 200 responses:", successful)
    print("Expected HTTP 422 responses:", sum(
        1 for item in results
        if item["status"] == 422
    ))


if __name__ == "__main__":
    main()