# Swiggy Care Copilot

### Predict Refund Risk, Triage Tickets and Answer From Policy

## 1. Project Overview

Swiggy Care Copilot is a machine-learning-based customer-care assistance system designed to support food-delivery customer service operations.

The project integrates customer segmentation, refund-risk prediction, ticket text classification, policy-based question answering and a tool-using customer-care agent with conversation memory.

The system helps customer-care teams:

- Identify orders with a higher probability of refund requests.
- Classify customer complaints into appropriate support categories.
- Retrieve relevant policies from a policy handbook.
- Generate policy-based answers.
- Retrieve order information and reuse conversation context.
- Expose the developed functionality through a FastAPI application.

**Important:** This project uses synthetic data and is an educational prototype. It does not use real Swiggy customer information or connect to Swiggy's production systems.

## 2. Project Objectives

The main objectives are:

1. Generate and audit a synthetic food-delivery dataset.
2. Perform customer segmentation using K-Means clustering.
3. Develop and evaluate refund-risk prediction models.
4. Build a ticket classification system using traditional machine learning and deep learning.
5. Implement a Retrieval-Augmented Generation (RAG) pipeline for policy question answering.
6. Integrate the components into a tool-using customer-care agent with conversation memory.
7. Expose the system through REST API endpoints using FastAPI.
8. Evaluate prediction performance, retrieval quality, fairness and API behaviour.

## 3. Technology Stack

| Area | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Deep Learning | PyTorch |
| Text Embeddings | Sentence Transformers |
| NLP | TF-IDF, Porter Stemmer |
| Clustering | K-Means |
| Retrieval | Cosine Similarity |
| API Development | FastAPI, Uvicorn |
| Data Validation | Pydantic |
| Model Persistence | Joblib, PyTorch |
| Version Control | Git |
| Development Environment | VS Code, Anaconda |

## 4. Project Architecture

The system consists of six major components.

```text
                    Swiggy Care Copilot
                            |
          +-----------------+-----------------+
          |                 |                 |
       Part A             Part B            Part C
    Data Cleaning      Refund Risk       Ticket Text
    & Segmentation     Prediction        Classification
          |                 |                 |
          +-----------------+-----------------+
                            |
                           Part D
                      Policy RAG System
                            |
                           Part E
                     Tool-Using Agent
                    + Conversation Memory
                            |
                           Part F
                       FastAPI Layer
                            |
             +--------------+--------------+
             |              |              |
         /predict-risk    /triage         /ask
```

## 5. Application Demonstrations

The following demonstrations illustrate the core capabilities of the Swiggy Care Copilot system.

### 5.1 Order Lookup

Retrieves customer order information, including delivery details, order value, delivery time and customer attributes.

![Order Lookup](assets/screenshots/order_lookup.png)

### 5.2 Refund Risk Prediction

Predicts the probability of a refund request using the trained machine learning model and assigns a risk category.

![Refund Risk Prediction](assets/screenshots/refund_prediction.png)

### 5.3 Customer Ticket Classification

Automatically categorizes customer complaints using the trained NLP classification model.

![Ticket Classification](assets/screenshots/ticket_classification.png)

### 5.4 Policy-Based Question Answering

Retrieves relevant customer-care policies and generates answers grounded in the retrieved policy information.

![Policy Answering](assets/screenshots/policy_answer.png)

## 6. Project Structure

```text
Swiggy-Care-Copilot/
│
├── app.py
├── README.md
├── requirements.txt
│
├── assets/
│   └── screenshots/
│       ├── order_lookup.png
│       ├── refund_prediction.png
│       ├── ticket_classification.png
│       └── policy_answer.png
│
├── data/
│   ├── raw/
│   └── processed/
│       ├── orders_clean.csv
│       ├── orders_features.csv
│       ├── orders_model.csv
│       ├── customer_segments.csv
│       ├── segment_profiles.csv
│       ├── orders_train.csv
│       ├── orders_test.csv
│       ├── refund_predictions.csv
│       └── memory/
│
├── docs/
│   ├── data_audit.md
│   ├── eda_findings.md
│   ├── modelling_report.md
│   ├── text_report.md
│   ├── rag_report.md
│   ├── agent_report.md
│   └── api_log.md
│
├── models/
│   ├── segmenter.pkl
│   ├── model_v1.pkl
│   ├── model_v2.pkl
│   └── ticket_mlp_v1.pt
│
└── src/
    ├── generate_data.py
    ├── data.py
    ├── features.py
    ├── predict.py
    ├── predict_text.py
    ├── text.py
    ├── rag.py
    ├── llm.py
    ├── tools.py
    ├── agent.py
    ├── memory.py
    └── benchmark_predict.py
```

Additional scripts and generated files may exist in the repository.

## 7. Results Summary

### Part A: Data Audit and Customer Segmentation

The synthetic dataset was generated using `src/generate_data.py`.

#### Dataset Overview

| Description | Result |
|---|---:|
| Raw dataset rows | 4,080 |
| Raw dataset columns | 21 |
| Exact duplicate rows | 80 |
| Unique orders after cleaning | 4,000 |
| Distinct customers | 1,048 |
| Refund-request orders | 427 |
| Refund-request rate | 10.675% |
| Injected extreme order-value outliers | 8 |

#### Data Cleaning

- Removed 80 exact duplicate rows.
- Imputed missing restaurant ratings using the median.
- Imputed missing customer ages using the median.
- Identified high-value orders using the IQR method.
- Converted order dates into datetime format.
- Validated the cleaned dataset.

#### Feature Engineering

Created the following features:

- `order_month`
- `order_dayofweek`
- `is_weekend`
- `delay_min`
- `delay_ratio`
- `value_per_item`
- `distance_band`
- `membership_level_code`
- One-hot encoded city tier, cuisine, payment mode and weather.

#### Customer Segmentation

K-Means clustering was evaluated for K values from 2 to 6.

| K | Inertia | Silhouette Score |
|---|---:|---:|
| 2 | 1473.633819 | 0.533694 |
| 3 | 465.906147 | 0.700049 |
| 4 | 362.447989 | 0.582470 |
| 5 | 305.233051 | 0.577652 |
| 6 | 260.350468 | 0.491857 |

K = 3 was selected because it produced the highest silhouette score.

#### Final Segment Profiles

| Segment | Customers | Avg. Orders (90d) | Avg. Order Value (₹) | Avg. Tenure (Days) | Refund Rate |
|---|---:|---:|---:|---:|---:|
| 0 | 366 | 2.221 | 325.95 | 60.99 | 11.4% |
| 1 | 412 | 14.005 | 278.59 | 704.57 | 9.9% |
| 2 | 270 | 5.122 | 740.00 | 510.99 | 12.8% |

**Conclusion:** Three distinct customer groups were identified based on ordering behaviour, spending and customer tenure.

Detailed results: `docs/data_audit.md` and `docs/eda_findings.md`.

### Part B: Refund-Risk Prediction

The objective was to predict whether an order would result in a refund request.

Target variable:

`refund_requested`

Multiple machine-learning models were trained and evaluated.

#### Baseline

The Always-No-Refund baseline achieved an accuracy of 0.8938.

Logistic Regression achieved:

| Metric | Result |
|---|---:|
| Accuracy | 0.9137 |
| Precision | 0.9000 |
| Recall | 0.2118 |
| F1-score | 0.3429 |
| ROC-AUC | 0.7856 |

#### Tuned Model Comparison

| Model | Best Cross-Validation Average Precision |
|---|---:|
| Tuned Random Forest | 0.3916 |
| Tuned XGBoost | 0.4004 |

The tuned XGBoost model was selected as the champion because it achieved the higher cross-validation Average Precision.

#### Champion Model Test Results

| Metric | Tuned XGBoost |
|---|---:|
| Precision | 0.9444 |
| Recall | 0.2000 |
| F1-score | 0.3301 |
| ROC-AUC | 0.7751 |

#### Risk Threshold Selection

The selected risk threshold is:

`RISK_THRESHOLD = 0.20`

The threshold was selected using a business-cost approach.

- False-positive cost: ₹15.
- False-negative cost: ₹120.

At threshold 0.20:

| Metric | Result |
|---|---:|
| True Negatives | 641 |
| False Positives | 74 |
| False Negatives | 47 |
| True Positives | 38 |
| Precision | 0.3393 |
| Recall | 0.4471 |
| F1-score | 0.3858 |
| Estimated Cost | ₹6,750 |

The lower threshold increases refund-risk detection compared with the default 0.50 threshold.

#### Fairness Evaluation

The model was evaluated across Metro and Tier-2 city groups.

| Metric | Metro | Tier-2 |
|---|---:|---:|
| Sample Size | 634 | 166 |
| Actual Refund Cases | 67 | 18 |
| Predicted High-Risk Share | 12.46% | 19.88% |
| Recall | 43.28% | 50.00% |
| Precision | 36.71% | 27.27% |

The evaluation is exploratory because the Tier-2 group contains only 18 actual refund cases.

The threshold was also selected using the held-out test set, so these fairness results should not be treated as independent production validation.

Detailed results: `docs/modelling_report.md`.

### Part C: Ticket Text Classification

The objective was to classify customer-support tickets into six categories.

#### Dataset

- Total tickets: 900.
- Training samples: 720.
- Testing samples: 180.
- Six balanced categories, with 150 tickets per category.

Categories:

1. `app_or_account`
2. `food_quality`
3. `late_delivery`
4. `payment_failure`
5. `refund_status`
6. `wrong_or_missing_item`

#### Text Preprocessing

The preprocessing pipeline included:

- Lowercasing.
- URL removal.
- Order-reference removal.
- Mention and hashtag removal.
- Punctuation and digit removal.
- Tokenization.
- Stop-word removal.
- Porter stemming.

The TF-IDF vocabulary contained 170 features.

#### Model Comparison

| Model | Test Accuracy | Macro F1 |
|---|---:|---:|
| TF-IDF + Logistic Regression | 0.9500 | 0.9500 |
| Sentence Transformer + PyTorch MLP | 0.9722 | 0.9722 |

The PyTorch MLP achieved the stronger test macro-F1 score.

The MLP architecture was:

`384 → 128 → 64 → 6`

The model used `all-MiniLM-L6-v2` sentence embeddings.

Results:

- Correct predictions: 175 out of 180.
- Incorrect predictions: 5 out of 180.
- Macro-F1: 0.9722.

Detailed results: `docs/text_report.md`.

### Part D: Policy Retrieval and RAG

The objective was to retrieve relevant policies from the policy handbook and generate policy-based answers.

#### Implementation

- Section-based chunking.
- Fixed-size chunking.
- Sentence-transformer embeddings.
- 384-dimensional embedding vectors.
- Cosine similarity retrieval.
- Top-3 policy retrieval.
- Deterministic mock LLM for answer generation.
- Minimum similarity threshold: `MIN_SCORE = 0.15`.

#### Retrieval Evaluation

Twelve labelled queries were used for retrieval evaluation.

| Retrieval Method | Hit@1 | Hit@3 |
|---|---:|---:|
| Section Semantic | 83.33% | 91.67% |
| Fixed-Size Semantic | 83.33% | 91.67% |
| Keyword Baseline | 41.67% | 75.00% |

Section-based chunking was selected because it preserves complete policy sections.

#### RAG Answer Evaluation

- Correct in-scope policy answers: 10 out of 12.
- Correct-answer rate: 83.33%.
- Incorrectly refused in-scope questions: 0 out of 12.
- Correctly refused out-of-scope questions: 3 out of 3.

The system returns:

`No policy found for this question.`

when no sufficiently relevant policy is retrieved.

The LLM component is deterministic and does not require a paid external API.

Detailed results: `docs/rag_report.md`.

### Part E: Tool-Using Agent with Memory

The agent integrates the previously developed components into a single customer-care assistant.

#### Integrated Tools

| Tool | Function | Purpose |
|---|---|---|
| Order Lookup | `lookup_order()` | Retrieves order details |
| Refund Risk | `refund_risk_tool()` | Predicts refund probability |
| Ticket Classification | `ticket_classification_tool()` | Classifies customer complaints |
| Policy Answer | `policy_answer_tool()` | Retrieves and answers policy questions |

#### Conversation Memory

The `ConversationMemory` class supports:

- Session-based conversations.
- Storing user and assistant messages.
- Retrieving conversation history.
- Generating conversation context.
- JSON-based persistence.
- Loading previous conversations.
- Clearing conversation history.

Memory files are stored in:

`data/processed/memory/`

The agent uses deterministic, keyword-based routing to select the appropriate tool.

#### Agent Testing

Four customer scenarios were successfully tested.

| Scenario | Selected Tool | Result |
|---|---|---|
| Order lookup | `order_lookup` | Successfully retrieved order ORD001627 |
| Refund-risk prediction | `refund_risk` | Probability 0.2489; High Risk |
| Ticket classification | `ticket_classification` | food_quality; confidence 0.9668 |
| Policy question | `policy_answer` | Correctly retrieved P01 |

The agent successfully reused the order ID from an earlier message when the customer asked about refund risk.

Detailed results: `docs/agent_report.md`.

### Part F: FastAPI Deployment and Testing

The project exposes its functionality through a FastAPI application.

#### API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Checks API health and model version |
| POST | `/predict-risk` | Predicts refund probability |
| POST | `/triage` | Classifies a support ticket |
| POST | `/ask` | Processes a customer question using the agent |

#### API Testing Summary

Each POST endpoint was tested with three valid requests and one invalid request.

| Endpoint | Successful Requests | Invalid Requests |
|---|---:|---:|
| `/predict-risk` | 3 | 1 |
| `/triage` | 3 | 1 |
| `/ask` | 3 | 1 |
| **Total** | **9** | **3** |

- Valid requests returned HTTP 200.
- Invalid requests returned HTTP 422.
- Input validation was implemented using Pydantic.
- Conversation sessions are maintained using session IDs.

#### Example Refund-Risk Response

```json
{
  "order_id": "ORD001627",
  "refund_probability": 0.248884379863739,
  "risk_threshold": 0.2,
  "is_high_risk": true
}
```

#### Example Ticket Classification Response

```json
{
  "ticket_text": "My food arrived cold and spilled.",
  "predicted_category": "food_quality",
  "confidence": 0.9948
}
```

#### Example Policy Answer Response

```json
{
  "session_id": "api-log-session-1",
  "answer": "When an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. [P01]",
  "trace": {
    "selected_tool": "policy_answer"
  }
}
```

The actual API response also includes the full tool result in the trace.

Detailed request/response pairs and response times: `docs/api_log.md`.

## 8. Prediction Performance Benchmarks

The refund prediction module supports both real-time single-order prediction and batch prediction.

### Single-Order Prediction

The benchmark measured 100 warmed-up `predict_one()` calls.

| Metric | Result |
|---|---:|
| Number of calls | 100 |
| Total time | 3158.2037 ms |
| Average time | 31.582 ms |
| Minimum time | 16.1722 ms |
| Maximum time | 55.6753 ms |

The first warm-up call was excluded from the measurement.

### Batch Prediction

The batch prediction processed all 4,000 orders.

| Metric | Result |
|---|---:|
| Total orders | 4,000 |
| Total batch time | 93.5712 seconds |
| Average batch time per order | 23.3928 ms |
| Consistency check | Passed |

The batch timing includes the additional predictions used for the consistency check.

The first 20 orders were checked in memory before writing the output CSV. Predictions were required to agree within `1e-9`. CSV probabilities were written to six decimal places.

### Real-Time vs Batch Prediction

- Real-time prediction is suitable when a customer-care agent needs an immediate risk estimate for an individual order.
- Batch prediction is useful for periodic analysis of thousands of orders.
- Batch processing can support operational monitoring and prioritisation of orders.
- Real-time predictions are useful during an active customer-support conversation.
- Batch prediction is more suitable for scheduled reporting and offline analysis.

## 9. Installation and Setup

### Prerequisites

- Windows.
- Python.
- Anaconda or Miniconda.
- Visual Studio Code.
- Git.

### Step 1: Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>

cd Swiggy-Care-Copilot
```

Replace the placeholder with the actual public GitHub repository URL.

### Step 2: Create the Conda Environment

```bash
conda create -n swiggy_care_copilot python=3.14.4
```

### Step 3: Activate the Environment

```bash
conda activate swiggy_care_copilot
```

### Step 4: Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 5: Verify the Environment

```bash
python --version
```

Check XGBoost:

```bash
python -c "import xgboost; print(xgboost.__version__)"
```

Make sure VS Code is using the `swiggy_care_copilot` Conda interpreter.

## 10. Running the Project

Run commands from the project root directory.

### Start the FastAPI Server

```bash
python -m uvicorn app:app --reload
```

The API runs locally at:

`http://127.0.0.1:8000`

### API Documentation

Open the following address in your browser:

`http://127.0.0.1:8000/docs`

FastAPI provides interactive Swagger documentation for testing the endpoints.

### Health Check

```http
GET /health
```

Expected response:

```json
{
  "status": "healthy",
  "model_version": "model_v2"
}
```

### Refund-Risk Prediction

```http
POST /predict-risk
```

Example request:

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

### Ticket Classification

```http
POST /triage
```

Example request:

```json
{
  "ticket_text": "My food arrived cold and spilled."
}
```

### Policy Question Answering

```http
POST /ask
```

Example request:

```json
{
  "message": "What compensation is available for late delivery?",
  "session_id": "customer-session-1"
}
```

## 11. Model Card

### Model Name

Swiggy Care Copilot Refund-Risk Prediction Model.

### Intended Use

The refund-risk model is designed to estimate the probability that an order will result in a refund request.

Its intended use is to:

- Support customer-care prioritisation.
- Highlight potentially high-risk orders.
- Assist customer-care agents during investigations.
- Provide additional information for human decision-making.

The model is not intended to approve or reject refunds automatically.

### Training Data

- Synthetic food-delivery order data.
- 4,000 unique orders after duplicate removal.
- 427 refund-request cases.
- No real customer information.

### Model Performance

The tuned XGBoost model was selected as the champion model.

| Metric | Value |
|---|---:|
| Cross-validation Average Precision | 0.4004 |
| Test Precision | 0.9444 |
| Test Recall | 0.2000 |
| Test F1-score | 0.3301 |
| Test ROC-AUC | 0.7751 |

### Fairness Considerations

Fairness was explored across Metro and Tier-2 city groups.

The evaluation showed differences in predicted high-risk share, recall and precision.

However, the Tier-2 group had only 18 actual refund cases. Larger and more representative datasets are required before drawing reliable fairness conclusions.

### Limitations

1. The dataset is synthetic and may not represent real-world customer behaviour.
2. The model has limited recall at the selected threshold.
3. The threshold was selected using the held-out test set.
4. Fairness evaluation has limited statistical power.
5. Model performance may change when customer behaviour or delivery operations change.

### Human Oversight

Refund-risk predictions must be treated as decision-support information.

A human customer-care agent should review relevant order details, customer complaints and applicable policies before making a refund-related decision.

## 12. Monitoring and Retraining Strategy

The following are proposed monitoring signals and operational triggers. They are not claims that these conditions have already occurred.

| Monitoring Signal | Proposed Trigger | Recommended Action |
|---|---|---|
| Refund-risk model performance | ROC-AUC below 0.70 on a sufficiently large labelled monitoring sample | Investigate drift and evaluate retraining |
| Prediction data quality | Missing or unknown categorical feature rate above 5% | Investigate the data pipeline |
| Fairness | Metro vs Tier-2 recall difference exceeds 10 percentage points | Review group performance and collect more validation data |
| Ticket classification | Macro-F1 falls below 0.90 on a labelled evaluation sample | Investigate classification errors and retrain if needed |
| Policy retrieval | Hit@1 falls below 80% on a labelled evaluation set | Review chunking, embeddings and retrieval threshold |
| API performance | Sustained increase in response latency | Investigate model loading and application performance |

Monitoring should also include:

- Changes in refund-request rates.
- Changes in input-feature distributions.
- Prediction probability distributions.
- Model calibration.
- API error rates.
- Policy retrieval failures.
- Customer-support category distributions.

Retraining should only be performed after checking data quality, evaluating the new model and comparing it against the existing version.

## 13. Versioning: Git and DVC

### Git Versioning

Git is used to track:

- Python source code.
- README and documentation.
- Configuration files.
- API implementation.
- Project development history.

Descriptive commits help identify changes made during Parts A–F.

### DVC Versioning

Data Version Control (DVC) is useful for tracking large datasets and machine-learning artifacts independently of normal Git source-code history.

It can track:

- Training datasets.
- Test datasets.
- Processed data.
- Trained models.
- Experiment outputs.

**Project status:** Git is used for source-code versioning. DVC is not currently documented as an implemented component of this project.

### Why Code Alone Is Not Enough

The same training code can produce different results if the underlying dataset changes.

Reproducing a particular model requires information about:

- Exact training-data version.
- Data preprocessing steps.
- Feature definitions.
- Random seeds.
- Package versions.
- Model hyperparameters.
- Training configuration.

Therefore, source-code versioning alone is insufficient to guarantee reproduction of a previously trained model. Data and model artifacts must also be preserved and versioned.

## 14. Responsible AI Checklist

| Responsible AI Item | Status | Evidence / Reason |
|---|---|---|
| Representativeness | Not fully met | Synthetic data does not represent the full diversity of real customers and delivery operations. |
| Missing Values and Outliers | Met for the implemented dataset | Median imputation and IQR-based high-value order identification were implemented. |
| Bias Evaluation | Partially met | Metro and Tier-2 fairness metrics were compared, but the Tier-2 positive sample is small. |
| Cross-Validation Stability | Partially met | Cross-validation was performed, but further validation on independent data is required. |
| Explainability | Partially met | Feature importance and permutation importance were examined; more detailed explanations are needed. |
| Privacy | Met for the project dataset | Synthetic data is used, and no real customer records are included. |
| Human Oversight | Partially met | Refund-risk estimates are intended to support human review, not replace customer-care decisions. |
| Continuous Monitoring | Not yet implemented | Monitoring signals and proposed triggers are documented for future operational use. |

## 15. Limitations and Future Improvements

The current system is an educational prototype and has several limitations.

Potential future improvements include:

1. Evaluate the models using larger, real-world representative datasets where legally and appropriately available.
2. Improve refund-risk recall while controlling false-positive costs.
3. Perform fairness evaluation with larger group-level samples.
4. Add model calibration and more detailed explainability.
5. Improve policy retrieval accuracy and reduce incorrect policy matches.
6. Replace deterministic agent routing with a more flexible planning mechanism if appropriate.
7. Add automated model and data monitoring.
8. Implement DVC for dataset and model artifact versioning.
9. Add authentication and production-grade API security before any real deployment.
10. Introduce more comprehensive integration and load testing.

## 16. Documentation

Detailed implementation and evaluation reports are available in the `docs/` directory.

| Document | Description |
|---|---|
| `data_audit.md` | Dataset overview, cleaning and feature engineering |
| `eda_findings.md` | Exploratory data analysis |
| `modelling_report.md` | Refund-risk model development and evaluation |
| `text_report.md` | Ticket classification experiments |
| `rag_report.md` | Policy retrieval and RAG evaluation |
| `agent_report.md` | Tool-using agent and conversation memory |
| `api_log.md` | API request/response testing and timings |

## 17. Conclusion

Swiggy Care Copilot demonstrates how multiple machine-learning and NLP components can be integrated into a customer-care assistance system.

The project covers the complete development workflow, from synthetic data generation and cleaning to model training, evaluation, policy retrieval, agent integration and API implementation.

The final system provides refund-risk estimates, classifies customer complaints, retrieves relevant policy information and maintains conversation context through a local tool-using agent.

The implementation uses local Python components and synthetic data, making it suitable as an educational machine-learning and AI engineering project.

---

**Project:** Swiggy Care Copilot  
**Development Environment:** Python, Conda and VS Code  
**API Framework:** FastAPI  
**Model Version:** model_v2  
**Data:** Synthetic  
**Deployment:** Local development server

