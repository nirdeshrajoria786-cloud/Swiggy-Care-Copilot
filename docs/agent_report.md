# Part E: Tool-Using Agent with Memory

## 1. Objective

The objective of Part E was to integrate the previously developed components into a customer-care agent that can select and execute appropriate tools, retrieve order information, predict refund risk, classify customer complaints, and answer questions using the policy handbook.

The agent also maintains conversation memory so that information shared in earlier messages, such as an order ID, can be reused in subsequent requests.

## 2. Agent Architecture

The Swiggy Care Copilot agent integrates the following components:

1. Order lookup from the processed order dataset.
2. Refund-risk prediction using the trained model.
3. Ticket classification using the trained PyTorch model and sentence-transformer embeddings.
4. Policy retrieval and answering using the RAG pipeline and deterministic mock LLM.
5. Conversation memory for maintaining previous user and assistant messages.

The agent uses a deterministic, rule-based routing mechanism to select the appropriate tool based on the customer's message.

### Architecture Flow

Customer Message → Conversation Memory → Tool Selection → Tool Execution → Agent Response → Conversation Memory

## 3. Implemented Tools

Four main tool functions were integrated into `src/tools.py`.

| Tool | Function | Purpose |
|---|---|---|
| Order Lookup | `lookup_order()` | Retrieves order information using an order ID. |
| Refund Risk | `refund_risk_tool()` | Predicts the probability of a refund request. |
| Ticket Classification | `ticket_classification_tool()` | Classifies a customer complaint into one of six categories. |
| Policy Answer | `policy_answer_tool()` | Retrieves relevant policy information and generates an answer. |

These tools reuse the models and functions developed in Parts B, C and D rather than implementing separate prediction systems.

## 4. Conversation Memory

The conversation memory component is implemented in `src/memory.py` using the `ConversationMemory` class.

The implementation supports:

- Creating a conversation session using a session ID.
- Storing user and assistant messages.
- Retrieving conversation history.
- Generating a text-based memory context.
- Saving conversation history in JSON format.
- Loading previously saved conversation history.
- Clearing conversation history.

Memory is persisted under:

`data/processed/memory/`

The agent uses conversation history to identify an order ID when a customer refers to an order without repeating its ID.

For example, after the customer mentions `ORD001627`, a subsequent request such as "What is the refund risk for this order?" can reuse the previously mentioned order ID.

## 5. Agent Implementation

The main agent is implemented in `src/agent.py` through the `SwiggyCareAgent` class.

Its main responsibilities are:

- Accepting customer messages.
- Storing messages in conversation memory.
- Extracting order IDs from current messages or previous conversation history.
- Selecting the appropriate tool using keyword-based routing rules.
- Executing the selected tool.
- Storing the resulting assistant response in conversation memory.

The routing mechanism is deterministic and does not require an external LLM API or API key.

## 6. Agent Testing and Results

The agent was tested using four customer scenarios.

### Test 1: Order Lookup

**Customer message:**

"My order ORD001627 arrived late."

**Selected tool:** `order_lookup`

**Result:**

- Order ID: ORD001627
- Promised ETA: 33 minutes
- Actual delivery time: 57 minutes
- Delivery delay: 24 minutes
- Order value: ₹864
- Customer city: Mumbai

The agent successfully retrieved the order details.

### Test 2: Refund-Risk Prediction Using Memory

**Customer message:**

"What is the refund risk for this order?"

**Selected tool:** `refund_risk`

**Result:**

| Metric | Result |
|---|---:|
| Order ID | ORD001627 |
| Refund probability | 0.2489 |
| Risk threshold | 0.20 |
| Risk level | High Risk |
| High-risk prediction | True |

The agent successfully reused the order ID from the previous conversation without requiring the customer to provide it again.

### Test 3: Ticket Classification

**Customer message:**

"Classify this complaint: My food arrived cold."

**Selected tool:** `ticket_classification`

**Result:**

| Metric | Result |
|---|---|
| Predicted category | food_quality |
| Confidence | 0.9668 |

The agent correctly classified the complaint as a food-quality issue.

### Test 4: Policy-Based Answer

**Customer message:**

"What compensation is available for late delivery?"

**Selected tool:** `policy_answer`

**Retrieved policy:** P01 - Late Delivery Compensation

**Result:**

- A delay of 30 minutes or more beyond the promised ETA qualifies for ₹50 wallet credit.
- A delay of 60 minutes or more qualifies for ₹100 wallet credit.
- Credits are added automatically within 24 hours.

The answer correctly referenced Policy P01.

## 7. Late-Delivery Policy Verification

The order lookup and policy-answering components were also considered together.

For order ORD001627:

- Promised ETA = 33 minutes.
- Actual delivery time = 57 minutes.
- Delay = 57 - 33 = 24 minutes.

According to Policy P01, the order does not qualify for late-delivery compensation because the delay is below the 30-minute threshold.

This demonstrates why the agent must compare actual delivery time against promised ETA rather than considering actual delivery time alone.

## 8. Limitations

The current implementation has the following limitations:

1. Tool selection uses predefined keyword-based routing rules rather than an autonomous language-model planner.
2. Policy retrieval can occasionally return a semantically similar but incorrect policy. Retrieval quality should be improved to reduce such cases.
3. Conversation memory stores message history, but it does not independently verify every fact mentioned by the customer.
4. Refund-risk predictions are model estimates and should support, not replace, human review.
5. The system uses synthetic data and is not connected to real Swiggy customer or order systems.

## 9. Conclusion

Part E successfully integrates the order lookup, refund-risk prediction, ticket classification and policy-answering components into a single tool-using customer-care agent.

Conversation memory allows the agent to reuse previously provided order IDs across messages. All four tested scenarios executed successfully, demonstrating integration between the components developed in Parts A, B, C and D.

The implementation uses local Python tools, JSON-based conversation memory and a deterministic mock LLM, so it does not require paid APIs or external LLM services.