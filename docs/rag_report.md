# Part D: Policy Retrieval and RAG Report

## 1. Objective

The objective of Part D is to build a Retrieval-Augmented Generation (RAG) component that retrieves relevant policies from the synthetic Care Policy Handbook and generates policy-grounded responses.

The implementation uses the `all-MiniLM-L6-v2` sentence-transformer model for semantic embeddings. The system runs locally and uses a deterministic mock LLM rather than a paid or external LLM API.

## 2. Policy Chunking

Two chunking approaches were implemented and evaluated.

| Chunking method | Number of chunks | Description |
|---|---:|---|
| Section-based | 12 | One complete chunk for each policy, P01–P12 |
| Fixed-size | 15 | The handbook was divided into consecutive 200-character chunks |

### Section-based chunking

The section-based chunker identifies policy headings using the policy IDs and stores each complete policy as an individual chunk. Each chunk contains its chunk ID, policy ID and original policy text.

This approach preserves the relationship between a policy heading and its corresponding policy content.

### Fixed-size chunking

The fixed-size chunker divides the handbook into 200-character segments. This creates boundaries that do not necessarily follow sentence or policy boundaries.

Examples of the resulting boundaries include:

1. `FIXED_001` ends with: `...When it arrives 60 minutes or`
2. `FIXED_002` begins with: `more after the promised ETA...` and ends with: `...original paym`
3. `FIXED_003` begins with: `ent method. Wallet refunds...`

These examples demonstrate that fixed-size chunking can split a sentence or even a word across two chunks. As a result, a chunk may lack the context needed to understand a complete policy statement.

## 3. Embedding Generation

Both chunking methods were embedded using `all-MiniLM-L6-v2`.

| Metric | Section-based | Fixed-size |
|---|---:|---:|
| Number of chunks | 12 | 15 |
| Embedding dimensions | 384 | 384 |

The generated embedding shapes were:

- Section embeddings: `(12, 384)`
- Fixed-size embeddings: `(15, 384)`

The 384-dimensional vectors represent the semantic content of each policy chunk.

## 4. Cosine Similarity Verification

A custom cosine similarity function was implemented using the dot product and vector magnitudes:

\[
\text{Cosine Similarity}(A,B) =
\frac{A \cdot B}{\|A\|\|B\|}
\]

The implementation was compared against `sklearn.metrics.pairwise.cosine_similarity`.

| Verification metric | Result |
|---|---:|
| Vector pairs tested | 20 |
| Largest absolute difference | 5.9604645 × 10⁻⁸ |
| Required tolerance | Less than 1 × 10⁻⁶ |
| Verification | Successful |

The difference was substantially below the required tolerance, confirming that the custom implementation produces results consistent with scikit-learn.

## 5. Policy Store and Semantic Retrieval

The section-based policy embeddings were saved to:

`data/processed/policy_store.json`

Each stored entry contains:

- Chunk ID
- Policy ID
- Original policy text
- Embedding vector

The `retrieve(query, k=3)` function embeds the incoming query, calculates cosine similarity against the stored policy vectors, sorts the results in descending similarity order and returns the top three matches.

A retrieval test was performed using:

**Query:** My food arrived one hour late. Do I get compensation?

| Rank | Retrieved policy | Similarity score |
|---:|---|---:|
| 1 | P04 | 0.5845 |
| 2 | P01 | 0.4917 |
| 3 | P03 | 0.4603 |

The result demonstrates that semantic retrieval can identify related policy content, but the highest-scoring result is not necessarily the correct policy. This limitation is addressed through retrieval evaluation and the later confidence-threshold check.

## 6. Retrieval Evaluation

Twelve labelled questions were evaluated using three retrieval approaches:

1. Section-based semantic retrieval
2. Fixed-size semantic retrieval
3. Keyword-based retrieval

The keyword baseline lowercases the query, removes stop words and scores each chunk by the number of remaining query words it contains.

### Top-1 results

| # | Expected | Section-based | Fixed-size | Keyword-based |
|---:|---|---|---|---|
| 1 | P01 | P04 | P04 | P04 |
| 2 | P02 | P02 | P02 | P02 |
| 3 | P03 | P03 | P03 | P01 |
| 4 | P04 | P04 | P04 | P01 |
| 5 | P05 | P05 | P05 | P02 |
| 6 | P06 | P06 | P06 | P01 |
| 7 | P07 | P07 | P07 | P07 |
| 8 | P08 | P08 | P08 | P01 |
| 9 | P09 | P09 | P09 | P09 |
| 10 | P10 | P10 | P10 | P10 |
| 11 | P11 | P11 | P06 | P11 |
| 12 | P12 | P03 | P12 | P02 |

For fixed-size retrieval, the returned chunk was mapped to the policy section it overlaps. A result counts as correct when its chunk overlaps the expected policy section.

### Retrieval performance

| Retrieval method | Hit@1 | Hit@3 |
|---|---:|---:|
| Section-based semantic | 10/12 (83.33%) | 11/12 (91.67%) |
| Fixed-size semantic | 10/12 (83.33%) | 11/12 (91.67%) |
| Keyword-based | 5/12 (41.67%) | 9/12 (75.00%) |

Semantic retrieval performed substantially better than the keyword baseline in this evaluation.

### Keyword retrieval failures and vocabulary gaps

- **Question 1:** The query describes food arriving after an hour, while P01 uses the terms promised ETA and wallet credit. P04 receives a higher keyword score because of the word "food".
- **Question 3:** "Forgot to include" and "raita" express a missing-item complaint, while P03 uses "missing" and "incorrect".
- **Question 4:** "Stone cold and soggy" differs from the policy wording "cold, stale, spilled or unhygienic". The keyword method ranks P04 lower.
- **Question 5:** "Amount debited" and "did not go through" differ from P05's wording "money is deducted" and "order is not confirmed".
- **Question 6:** The query describes paying cash for a 3000-rupee order, while P06 expresses the rule using Cash on Delivery and a 2000 INR limit.
- **Question 8:** "Two coupons together" differs from the policy's wording "only one promo code".
- **Question 12:** "Nobody solved my issue for three days" describes an unresolved ticket, while P12 uses the terms "unresolved for 48 hours" and "escalated".

### Semantic retrieval failures

- **Question 1:** Both semantic methods rank P04 above P01. The query contains strong food-quality-related wording, which can make P04 appear relevant even though the intended question concerns late-delivery compensation.
- **Question 12:** Section-based retrieval ranks P03 above P12. The query describes an unresolved issue without explicitly mentioning escalation. Fixed-size retrieval identifies P12 in its top result.
- **Question 11:** Fixed-size retrieval ranks P06 above P11. Splitting the handbook into fixed-size chunks can separate useful membership context and create less coherent retrieval units.

## 7. RAG Versus Fine-Tuning

Retrieval is suitable for a care policy handbook because policy rules can change frequently.  
For example, the 30-minute and 60-minute late-delivery compensation thresholds may be updated.  
With RAG, the policy document and its embeddings can be updated without retraining a language model.  
This makes policy maintenance faster and reduces the risk of answering from outdated policy knowledge.  
Retrieval also provides the source policy ID, making answers easier to verify.  
Fine-tuning would be less suitable for frequently changing policy thresholds because the model would need to be retrained to incorporate each change.  
However, the Part C ticket classification task is better handled by a trained classifier.  
A classifier learns patterns across labelled ticket examples and can predict a ticket category directly, rather than retrieving a policy passage.

## 8. Prompt Construction and Mock LLM

**Status: In progress.**

The next implementation step creates `src/llm.py` and `prompts/system_prompt.md`.

The prompt will contain five labelled sections:

- Goal
- Context
- Constraint
- Format
- Example

The deterministic mock LLM will use only the first retrieved context chunk and append its source policy ID. It will return the exact refusal message when the context is marked insufficient.

## 9. Hallucination Check and Confidence Threshold

**Status: Pending Step 6.**

The final report will include:

- Top-1 similarity scores for all 12 in-scope and 3 out-of-scope questions.
- The selected `MIN_SCORE` and the evidence used to select it.
- The number of in-scope questions that return the correct policy ID.
- The number of out-of-scope questions correctly refused.
- The number of in-scope questions wrongly refused by the threshold.


## 8. Hallucination Check and Confidence Threshold

### Evaluation Setup

The RAG answering system was evaluated using 15 questions:

- 12 in-scope questions covering policies P01–P12.
- 3 out-of-scope questions unrelated to the policy handbook.

The similarity threshold was initially set to 0.40. During evaluation, this threshold incorrectly rejected three in-scope questions.

After inspecting the similarity scores, the threshold was adjusted to **MIN_SCORE = 0.15**.

### Threshold Selection

The lowest similarity score among the in-scope questions was 0.2763, while the highest score among the out-of-scope questions was 0.1381.

Therefore, 0.15 was selected because it separates the observed in-scope and out-of-scope score ranges.

### Final Evaluation Results

| Metric | Result |
|---|---:|
| Correct in-scope policy answers | 10/12 (83.33%) |
| Incorrectly refused in-scope questions | 0/12 |
| Correctly refused out-of-scope questions | 3/3 (100%) |
| Incorrect policy answers | 2/12 |
| Minimum similarity threshold | 0.15 |

### Retrieval Errors

Two in-scope questions retrieved an incorrect policy:

1. The question about food arriving after an hour retrieved P04 instead of P01. The semantic similarity with food-quality terminology caused the incorrect ranking.
2. The question about an unresolved issue for three days retrieved P03 instead of P12. The retrieval system did not rank the escalation policy highest.

These errors demonstrate that passing the similarity threshold does not guarantee that the retrieved policy is correct.

### Out-of-Scope Refusal

All three out-of-scope questions were correctly refused:

- What is the capital of Australia?
- Recommend a good laptop under 60000 rupees.
- How do I invest in mutual funds?

Each returned the exact response:

`No policy found for this question.`

### Conclusion

The final threshold of 0.15 successfully rejected all three out-of-scope questions without incorrectly refusing any in-scope question in this evaluation.

The system achieved 83.33% correct policy identification. However, two retrieval-ranking errors remain. These results demonstrate the importance of evaluating both confidence thresholds and retrieval accuracy.

