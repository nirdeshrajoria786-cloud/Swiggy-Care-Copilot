# Part D: RAG Risk Assessment and Limitations

## 1. Objective

This document evaluates the reliability, limitations and potential risks of the Retrieval-Augmented Generation (RAG) component developed for the Swiggy Care Copilot.

The assessment considers retrieval accuracy, similarity thresholds, policy grounding and out-of-scope question handling.

## 2. Retrieval Accuracy Risk

The semantic retrieval system achieved a Hit@1 score of 83.33% and Hit@3 score of 91.67% using the section-based approach.

However, two of the twelve in-scope questions retrieved an incorrect policy as the top result.

Examples include:

- A late-delivery compensation question retrieving the food-quality policy P04 instead of P01.
- An unresolved-ticket escalation question retrieving P03 instead of P12.

These errors demonstrate that semantic similarity does not always identify the correct business policy.

**Risk:** Incorrect retrieval may result in customers receiving information based on an unrelated policy.

**Mitigation:** Evaluate retrieval results against labelled questions and consider additional policy-specific validation before generating an answer.

## 3. Similarity Threshold Risk

The final similarity threshold was set to 0.15.

The evaluation achieved:

- 10/12 correct in-scope policy answers.
- 0/12 incorrectly refused in-scope questions.
- 3/3 correctly refused out-of-scope questions.

However, the threshold was selected using a relatively small evaluation set of 15 questions.

**Risk:** The selected threshold may not perform equally well on new customer questions or different wording.

**Mitigation:** Validate the threshold using a larger and independent dataset containing diverse in-scope and out-of-scope queries.

## 4. Policy Chunking Risk

Section-based chunking preserves complete policy sections and their corresponding policy IDs.

Fixed-size chunking can split sentences and words across chunk boundaries, potentially removing important context.

**Risk:** Incomplete chunks may reduce retrieval relevance and make policy interpretation more difficult.

**Mitigation:** Prefer section-based chunking for the current policy handbook and reassess the chunking strategy when the handbook structure changes.

## 5. Mock LLM Limitation

The current implementation uses a deterministic mock LLM rather than an external generative language model.

This provides predictable outputs and supports local testing.

However, it does not reproduce the full capabilities or potential failure modes of a production generative model.

**Risk:** The current evaluation cannot establish how a real LLM would handle ambiguous policy questions or generate unsupported statements.

**Mitigation:** Conduct additional evaluation before integrating a production LLM, including tests for unsupported claims, incorrect policy interpretation and source attribution.

## 6. Out-of-Scope Question Handling

The system correctly refused all three out-of-scope questions in the current evaluation.

It returned:

`No policy found for this question.`

**Risk:** A small test set cannot establish reliable refusal behaviour for every possible unrelated or ambiguous query.

**Mitigation:** Expand the out-of-scope evaluation dataset and test queries that are unrelated, ambiguous or only loosely connected to the policy handbook.

## 7. Overall Risk Assessment

| Risk area | Observed limitation | Recommended action |
|---|---|---|
| Retrieval accuracy | Two incorrect top-ranked policies | Improve retrieval evaluation |
| Similarity threshold | Selected using a small dataset | Validate on independent queries |
| Chunking | Fixed-size chunks can split context | Prefer complete policy sections |
| LLM generation | Deterministic mock implementation | Test a production LLM separately |
| Out-of-scope handling | Only three questions evaluated | Expand refusal testing |

## 8. Conclusion

The RAG component demonstrates useful policy retrieval and refusal behaviour in the current evaluation.

Semantic retrieval outperformed the keyword baseline, and the selected threshold correctly rejected all three tested out-of-scope questions.

Nevertheless, two incorrect policy retrievals remain, and the evaluation dataset is relatively small.

The system should therefore be treated as an evaluated prototype rather than a fully production-validated policy assistant.

Further validation, improved retrieval accuracy and monitoring are recommended before production deployment.