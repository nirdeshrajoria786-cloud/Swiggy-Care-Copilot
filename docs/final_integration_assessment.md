# Final Integration Assessment — Swiggy Care Copilot

## 1. Project Overview

Swiggy Care Copilot is an integrated customer-support prototype designed to assist with refund-risk prediction, customer-ticket classification, policy-based question answering, and order-related support.

The project combines machine learning, natural language processing, semantic retrieval, conversation memory, and API development into a single customer-care workflow.

The implementation is organized into six parts:

- **Part A:** Data generation, cleaning, exploratory data analysis, feature engineering, and customer segmentation.
- **Part B:** Refund-risk prediction and model evaluation.
- **Part C:** Customer-support ticket text classification.
- **Part D:** Retrieval-Augmented Generation (RAG) for policy-based answers.
- **Part E:** Tool-using customer-care agent with conversation memory.
- **Part F:** FastAPI endpoints for exposing the implemented functionality.

## 2. System Architecture and Component Integration

The project follows a modular architecture in which individual components perform specialized tasks.

### 2.1 Data Processing and Customer Segmentation

The data-processing pipeline prepares order data for downstream modelling.

It includes:
- Duplicate removal and missing-value handling.
- Feature engineering and categorical encoding.
- Exploratory analysis of order and refund patterns.
- K-Means customer segmentation.

Three customer segments were selected based on silhouette-score evaluation. The trained segmentation model and customer segment outputs were saved for reuse.

### 2.2 Refund-Risk Prediction

The refund-risk component uses engineered order features to estimate the probability of a refund request.

The implementation includes:
- Logistic Regression and tree-based model experiments.
- Random Forest and XGBoost hyperparameter tuning.
- Cross-validation and model-performance evaluation.
- Probability-threshold analysis.
- Saved model versions for inference.

A decision threshold of 0.20 was evaluated to improve refund-case identification compared with the default 0.50 threshold. This increases recall but also produces more false positives, so predictions should support human review rather than automatically determine refund eligibility.

### 2.3 Ticket Classification

The ticket-classification component identifies the category of a customer complaint.

It includes:
- Text cleaning and preprocessing.
- Bag-of-Words and TF-IDF feature extraction.
- Logistic Regression classification.
- Sentence-transformer embeddings and a PyTorch MLP classifier.

The sentence-embedding model achieved an accuracy and macro F1-score of approximately 0.9722 on the evaluated test set.

### 2.4 Policy Retrieval

The RAG component retrieves relevant policy sections using semantic similarity.

It uses:
- Sentence-transformer embeddings.
- A local policy knowledge store.
- Cosine-similarity-based retrieval.
- A deterministic mock language-model response component.

The retrieval evaluation achieved 83.33% Hit@1 and 91.67% Hit@3 for the section-based semantic retrieval approach.

The implementation uses a similarity threshold to distinguish relevant policy queries from out-of-scope questions. Incorrect retrieval and refusal decisions remain possible.

### 2.5 Tool-Using Agent and Memory

The Part E agent integrates the project components through specialized tools.

The implemented tools include:
- Order lookup.
- Refund-risk prediction.
- Ticket classification.
- Policy-based question answering.

The `SwiggyCareAgent` uses deterministic keyword-based routing to select tools. Conversation memory stores and retrieves information using session identifiers and JSON-based persistence.

The agent is therefore a deterministic tool-using workflow rather than an autonomous LLM planning system.

### 2.6 FastAPI Integration

The Part F API exposes the main customer-support functionality through three POST endpoints:

| Endpoint | Purpose |
|---|---|

| `/predict-risk` | Predicts refund risk for an order. |
| `/triage` | Classifies a customer-support ticket. |
| `/ask` | Retrieves and returns relevant policy information. |

Request validation is implemented using Pydantic models. Invalid requests are rejected with HTTP 422 responses.

The API was tested with valid and invalid requests, and the results were recorded in `docs/api_log.md`.

## 3. Integration and Testing Evidence

| Component | Evaluation Evidence | Result |
|---|---|---|
| Customer segmentation | K-Means silhouette analysis | K=3 selected; silhouette score 0.7000 |
| Refund-risk prediction | Model evaluation and threshold analysis | Multiple models evaluated; threshold 0.20 examined |
| Ticket classification | Held-out test evaluation | Accuracy and macro F1 approximately 0.9722 |
| Policy retrieval | 12 labelled queries | Hit@1 83.33%; Hit@3 91.67% |
| RAG response handling | 15 questions | 10/12 correct in-scope answers; 3/3 out-of-scope questions correctly refused |
| Agent workflow | Four tool scenarios | Individual tool workflows tested |
| API | Three endpoints | Three valid and one invalid request tested per endpoint |

### 3.1 API Performance Summary

| Endpoint | Valid Request Latencies (ms) | Invalid Request Latency (ms) |
|---|---|---:|
| `/predict-risk` | 326.446, 54.628, 48.450 | 29.428 |
| `/triage` | 1346.754, 34.453, 50.962 | 5.537 |
| `/ask` | 67.642, 70.715, 139.202 | 22.716 |

These measurements are observations from recorded test runs, not production-grade performance guarantees.

## 4. Reproducibility and Project Organization

The project uses a modular directory structure:

- `data/raw/` — source datasets and policy information.
- `data/processed/` — cleaned datasets and generated outputs.
- `models/` — saved models and model registry.
- `src/` — reusable implementation modules.
- `docs/` — technical reports and evaluation documentation.
- `notebooks/` — exploratory analysis scripts.

Dependencies are recorded in `requirements.txt`.

Start the FastAPI application from the project root using:

```powershell
python -m uvicorn app:app --reload
```

The local application address is `http://127.0.0.1:8000`.

## 5. Limitations and Risks

### 5.1 Synthetic Data

The project uses synthetic data. Model performance on synthetic data does not establish equivalent performance on real Swiggy customer data.

### 5.2 Refund Prediction

The model estimates refund-request probability. It does not independently establish refund eligibility. The selected threshold involves a trade-off between recall and false positives.

### 5.3 Ticket Classification

Performance may change with different customer writing styles, languages, spelling variations, and unseen complaint patterns.

### 5.4 Policy Retrieval

Semantic retrieval can return incorrect or incomplete policy sections. Uncertain or high-impact cases require appropriate review.

### 5.5 Agent Routing and Memory

The agent uses deterministic keyword-based routing and may not correctly interpret ambiguous messages. Conversation memory does not independently verify stored information.

### 5.6 API and Deployment

The API received limited local testing. Production deployment would require authentication, authorization, monitoring, rate limiting, concurrency testing, and robust error handling.

## 6. Overall Assessment

The project combines six implementation parts into a modular customer-care prototype.

Its capabilities include:

1. Order-data preparation and analysis.
2. Customer segmentation using K-Means.
3. Refund-risk prediction.
4. Customer-support ticket classification.
5. Semantic policy retrieval.
6. Tool-based customer-query routing.
7. Session-based conversation memory.
8. FastAPI endpoint integration.

The recorded evaluations provide evidence that the components function within the tested project environment. However, synthetic data, deterministic routing, limited API testing, and possible prediction or retrieval errors mean that this should be treated as a prototype rather than a production-ready system.

## 7. Conclusion

Swiggy Care Copilot demonstrates how machine learning, NLP, semantic retrieval, tool integration, and API development can be combined to support customer-care workflows.

It establishes a modular foundation for refund-risk assessment, ticket triage, policy-based responses, and order-related support.

Future improvements should focus on real-world data validation, improved conversational understanding, stronger policy-grounding mechanisms, expanded automated testing, and production-grade deployment controls.