# Swiggy Care Copilot - API Testing Log

## Server Configuration

Server start command:

```powershell
python -m uvicorn app:app --reload
```

Base URL: `http://127.0.0.1:8000`

## Testing Summary

| Endpoint | Valid Requests | Invalid Requests |
|---|---:|---:|
| POST /predict-risk | 3 | 1 |
| POST /triage | 3 | 1 |
| POST /ask | 3 | 1 |

## /predict-risk

### Request 1

**HTTP Status:** 200

**Response Time:** 326.446 ms

**Request JSON:**

```json
{
    "order_id": "ORD001627",
    "customer_id": "C0878",
    "order_date": "2026-03-16",
    "order_hour": 22,
    "city": "Mumbai",
    "membership_level": "Silver",
    "items_count": 4,
    "order_value_inr": 864,
    "delivery_distance_km": 3,
    "promised_eta_min": 33,
    "actual_delivery_min": 57,
    "restaurant_rating": 3.4,
    "customer_age": 29,
    "customer_tenure_days": 654,
    "orders_last_90d": 4,
    "avg_order_value_inr": 766,
    "city_tier": "Metro",
    "cuisine_category": "Biryani",
    "payment_mode": "UPI",
    "weather": "Clear"
}
```

**Response JSON:**

```json
{
    "order_id": "ORD001627",
    "refund_probability": 0.248884379863739,
    "risk_threshold": 0.2,
    "is_high_risk": true
}
```

### Request 2

**HTTP Status:** 200

**Response Time:** 54.628 ms

**Request JSON:**

```json
{
    "order_id": "ORD001259",
    "customer_id": "C0788",
    "order_date": "2026-06-17",
    "order_hour": 14,
    "city": "Jaipur",
    "membership_level": "Gold",
    "items_count": 4,
    "order_value_inr": 276,
    "delivery_distance_km": 6.5,
    "promised_eta_min": 44,
    "actual_delivery_min": 55,
    "restaurant_rating": 4.1,
    "customer_age": 21,
    "customer_tenure_days": 633,
    "orders_last_90d": 21,
    "avg_order_value_inr": 337,
    "city_tier": "Tier-2",
    "cuisine_category": "North Indian",
    "payment_mode": "UPI",
    "weather": "Clear"
}
```

**Response JSON:**

```json
{
    "order_id": "ORD001259",
    "refund_probability": 0.03619149327278137,
    "risk_threshold": 0.2,
    "is_high_risk": false
}
```

### Request 3

**HTTP Status:** 200

**Response Time:** 48.45 ms

**Request JSON:**

```json
{
    "order_id": "ORD003630",
    "customer_id": "C0361",
    "order_date": "2026-02-27",
    "order_hour": 23,
    "city": "Delhi",
    "membership_level": "Gold",
    "items_count": 3,
    "order_value_inr": 241,
    "delivery_distance_km": 3.4,
    "promised_eta_min": 25,
    "actual_delivery_min": 25,
    "restaurant_rating": 4.1,
    "customer_age": 35,
    "customer_tenure_days": 555,
    "orders_last_90d": 15,
    "avg_order_value_inr": 290,
    "city_tier": "Metro",
    "cuisine_category": "Fast Food",
    "payment_mode": "UPI",
    "weather": "Clear"
}
```

**Response JSON:**

```json
{
    "order_id": "ORD003630",
    "refund_probability": 0.025968516245484352,
    "risk_threshold": 0.2,
    "is_high_risk": false
}
```

### Request 4

**HTTP Status:** 422

**Response Time:** 29.428 ms

**Request JSON:**

```json
{
    "order_id": "ORD001627",
    "customer_id": "C0878",
    "order_date": "2026-03-16",
    "order_hour": 22,
    "city": "Mumbai",
    "membership_level": "Silver",
    "items_count": 0,
    "order_value_inr": 864,
    "delivery_distance_km": 3,
    "promised_eta_min": 33,
    "actual_delivery_min": 57,
    "restaurant_rating": 3.4,
    "customer_age": 29,
    "customer_tenure_days": 654,
    "orders_last_90d": 4,
    "avg_order_value_inr": 766,
    "city_tier": "Metro",
    "cuisine_category": "Biryani",
    "payment_mode": "UPI",
    "weather": "Clear"
}
```

**Response JSON:**

```json
{
    "detail": [
        {
            "type": "greater_than",
            "loc": [
                "body",
                "items_count"
            ],
            "msg": "Input should be greater than 0",
            "input": 0,
            "ctx": {
                "gt": 0
            }
        }
    ]
}
```

## /triage

### Request 1

**HTTP Status:** 200

**Response Time:** 1346.754 ms

**Request JSON:**

```json
{
    "ticket_text": "My food arrived cold and spilled."
}
```

**Response JSON:**

```json
{
    "ticket_text": "My food arrived cold and spilled.",
    "predicted_category": "food_quality",
    "confidence": 0.9948
}
```

### Request 2

**HTTP Status:** 200

**Response Time:** 34.453 ms

**Request JSON:**

```json
{
    "ticket_text": "My order is very late."
}
```

**Response JSON:**

```json
{
    "ticket_text": "My order is very late.",
    "predicted_category": "late_delivery",
    "confidence": 0.9985
}
```

### Request 3

**HTTP Status:** 200

**Response Time:** 50.962 ms

**Request JSON:**

```json
{
    "ticket_text": "Payment was deducted but my order failed."
}
```

**Response JSON:**

```json
{
    "ticket_text": "Payment was deducted but my order failed.",
    "predicted_category": "payment_failure",
    "confidence": 0.9968
}
```

### Request 4

**HTTP Status:** 422

**Response Time:** 5.537 ms

**Request JSON:**

```json
{
    "ticket_text": "Hi"
}
```

**Response JSON:**

```json
{
    "detail": [
        {
            "type": "string_too_short",
            "loc": [
                "body",
                "ticket_text"
            ],
            "msg": "String should have at least 3 characters",
            "input": "Hi",
            "ctx": {
                "min_length": 3
            }
        }
    ]
}
```

## /ask

### Request 1

**HTTP Status:** 200

**Response Time:** 67.642 ms

**Request JSON:**

```json
{
    "message": "What compensation is available for late delivery?",
    "session_id": "api-log-session-1"
}
```

**Response JSON:**

```json
{
    "session_id": "api-log-session-1",
    "answer": "When an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request. [P01]",
    "trace": {
        "selected_tool": "policy_answer",
        "result": {
            "success": true,
            "query": "What compensation is available for late delivery?",
            "answer": "When an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request. [P01]",
            "policy_id": "P01",
            "similarity_score": 0.5903910554340929
        }
    }
}
```

### Request 2

**HTTP Status:** 200

**Response Time:** 70.715 ms

**Request JSON:**

```json
{
    "message": "What should I do if my food arrives cold?",
    "session_id": "api-log-session-2"
}
```

**Response JSON:**

```json
{
    "session_id": "api-log-session-2",
    "answer": "Complaints about cold, stale, spilled or unhygienic food must be raised within 1 hour of delivery. Verified complaints receive a refund of up to 100 percent of the affected item value and the restaurant is flagged for review. [P04]",
    "trace": {
        "selected_tool": "policy_answer",
        "result": {
            "success": true,
            "query": "What should I do if my food arrives cold?",
            "answer": "Complaints about cold, stale, spilled or unhygienic food must be raised within 1 hour of delivery. Verified complaints receive a refund of up to 100 percent of the affected item value and the restaurant is flagged for review. [P04]",
            "policy_id": "P04",
            "similarity_score": 0.5122465757994292
        }
    }
}
```

### Request 3

**HTTP Status:** 200

**Response Time:** 139.202 ms

**Request JSON:**

```json
{
    "message": "What happens if I receive the wrong item?",
    "session_id": "api-log-session-3"
}
```

**Response JSON:**

```json
{
    "session_id": "api-log-session-3",
    "answer": "A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery, whichever the customer prefers. [P03]",
    "trace": {
        "selected_tool": "policy_answer",
        "result": {
            "success": true,
            "query": "What happens if I receive the wrong item?",
            "answer": "A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery, whichever the customer prefers. [P03]",
            "policy_id": "P03",
            "similarity_score": 0.5960161221546953
        }
    }
}
```

### Request 4

**HTTP Status:** 422

**Response Time:** 22.716 ms

**Request JSON:**

```json
{
    "message": "",
    "session_id": "api-invalid-log"
}
```

**Response JSON:**

```json
{
    "detail": [
        {
            "type": "string_too_short",
            "loc": [
                "body",
                "message"
            ],
            "msg": "String should have at least 1 character",
            "input": "",
            "ctx": {
                "min_length": 1
            }
        }
    ]
}
```

