# Swiggy Care Copilot — Project Submission Checklist

## 1. Project Components

| Part | Description | Documentation |
|---|---|---|
| Part A | Data generation, cleaning, EDA, feature engineering, and customer segmentation | `data_audit.md`, `eda_findings.md` |
| Part B | Refund-risk prediction and model evaluation | `modelling_report.md`, `model_risk_assessment.md` |
| Part C | Customer-support ticket classification | `text_report.md`, `text_model_evaluation.md` |
| Part D | Policy retrieval using RAG | `rag_report.md`, `rag_risk_assessment.md` |
| Part E | Tool-using agent and conversation memory | `agent_report.md`, `agent_risk_assessment.md` |
| Part F | FastAPI endpoints and performance evaluation | `api_log.md`, `api_performance_assessment.md` |

## 2. Important Project Files

- `app.py` — FastAPI application.
- `requirements.txt` — Python dependencies.
- `README.md` — Project overview and instructions.
- `src/` — Implementation modules.
- `data/raw/` — Source datasets.
- `data/processed/` — Processed datasets and prediction outputs.
- `models/` — Saved models and model registry.
- `docs/` — Project documentation and evaluation reports.

## 3. Recorded Evaluation Evidence

- Three customer segments selected using K-Means evaluation.
- Refund-risk models compared and evaluated using classification metrics and threshold analysis.
- Ticket classification evaluated using Logistic Regression and a sentence-embedding MLP.
- Semantic policy retrieval evaluated using Hit@1 and Hit@3.
- Agent workflows tested for order lookup, refund-risk prediction, ticket classification, and policy questions.
- Three FastAPI POST endpoints tested with valid and invalid requests.
- API response times documented in `docs/api_log.md`.

## 4. Final Verification Before Submission

- [ ] Confirm all six project parts are present.
- [ ] Confirm `README.md` contains setup and execution instructions.
- [ ] Confirm `requirements.txt` contains the required dependencies.
- [ ] Confirm trained model files are present in `models/`.
- [ ] Confirm required processed datasets are present.
- [ ] Confirm documentation files are saved under `docs/`.
- [ ] Confirm the FastAPI application starts successfully.
- [ ] Confirm the three API endpoints are accessible.
- [ ] Confirm Git branch is `main`.
- [ ] Confirm at least 15 descriptive commits exist.
- [ ] Confirm no unintended files are staged or committed.

## 5. Submission Notes

The project is a prototype developed and evaluated using synthetic data and local testing.

The reported model metrics and API performance measurements represent the recorded experimental results. They should not be interpreted as guarantees of production performance.

Before submission, review the project instructions and verify that every required deliverable matches the assignment specification.