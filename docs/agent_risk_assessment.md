# Part E: Agent Reliability and Operational Risk Assessment

## 1. Objective

This document evaluates the operational reliability, limitations and potential risks of the Swiggy Care Copilot tool-using agent.

The assessment focuses on tool selection, conversation memory, model predictions, policy retrieval and integration reliability.

## 2. Tool Selection Risk

The agent uses predefined keyword-based routing rules to select the appropriate tool.

Although this approach is deterministic and easy to test, customer messages may contain ambiguous wording or multiple requests.

**Potential risk:** The agent may select an incorrect tool or fail to recognise the customer's actual intent.

**Recommended mitigation:**
- Expand routing rules to cover additional customer expressions.
- Test ambiguous and multi-intent messages.
- Provide a fallback response when the intended tool cannot be identified.

## 3. Conversation Memory Risk

The `ConversationMemory` component stores conversation history in JSON format and allows the agent to reuse previously provided order IDs.

However, stored conversation information is not independently verified.

**Potential risk:** An incorrect or outdated order ID may be reused in a subsequent request.

**Recommended mitigation:**
- Validate extracted order IDs against the order dataset.
- Confirm the order ID when multiple possible references exist.
- Handle missing or invalid conversation sessions safely.

## 4. Model Prediction Risk

The refund-risk and ticket-classification tools depend on trained machine-learning models.

Their outputs are predictions rather than guaranteed outcomes.

**Potential risk:** Incorrect predictions may result in inappropriate customer-support prioritisation or ticket categorisation.

**Recommended mitigation:**
- Monitor prediction performance using newly labelled data.
- Review uncertain or high-impact predictions.
- Retrain models when sufficient new training data becomes available.

## 5. Policy Retrieval Risk

The policy-answering tool uses the RAG component developed in Part D.

The existing evaluation identified cases where semantic retrieval ranked an incorrect policy above the expected policy.

**Potential risk:** The agent may provide an answer based on an unrelated policy.

**Recommended mitigation:**
- Improve retrieval accuracy.
- Preserve policy IDs and source references in responses.
- Return a refusal when retrieval confidence is insufficient.
- Validate policy-specific answers against the retrieved policy content.

## 6. Tool Execution and Integration Risk

The agent depends on multiple components, including order lookup, prediction models, ticket classification and policy retrieval.

A failure in one component may affect the overall customer interaction.

**Potential risk:** Missing model files, invalid inputs or tool execution errors may interrupt the agent's response.

**Recommended mitigation:**
- Validate inputs before executing tools.
- Handle exceptions and unavailable resources.
- Log tool execution failures.
- Test each tool independently as well as through the integrated agent.

## 7. Data and Privacy Considerations

Conversation memory is persisted as JSON files under:

`data/processed/memory/`

These files may contain customer messages and order references.

**Potential risk:** Persisted conversation data may expose information if file access is not appropriately restricted.

**Recommended mitigation:**
- Restrict access to memory files.
- Avoid storing unnecessary personal information.
- Define appropriate retention and deletion procedures.
- Use secure storage when moving beyond the local prototype.

## 8. Operational Risk Summary

| Risk area | Potential issue | Recommended mitigation |
|---|---|---|
| Tool routing | Incorrect intent detection | Expand routing rules and testing |
| Conversation memory | Incorrect order reference reuse | Validate order IDs |
| Model predictions | Incorrect classification or risk estimation | Monitor and validate predictions |
| Policy retrieval | Incorrect policy selection | Improve retrieval and source validation |
| Tool execution | Component failures | Exception handling and logging |
| Data privacy | Exposure of stored conversations | Access controls and retention policies |

## 9. Overall Assessment

The Swiggy Care Copilot successfully integrates multiple customer-support capabilities into one agent.

The existing tests demonstrate successful execution of order lookup, refund-risk prediction, ticket classification and policy answering.

However, the implementation remains a prototype with deterministic routing, local JSON memory and synthetic data.

Before production deployment, additional testing, stronger input validation, improved retrieval reliability and appropriate data-protection controls are recommended.

## 10. Conclusion

The agent provides a functional foundation for automated customer-support assistance.

Its reliability depends on the correctness of individual tools, the quality of stored conversation context and the accuracy of the underlying machine-learning models.

Human oversight and continuous monitoring should remain part of the operational design, particularly for refund-related decisions and policy-based responses.