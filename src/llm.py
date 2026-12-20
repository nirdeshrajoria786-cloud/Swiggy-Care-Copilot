import re
from pathlib import Path

from rag import retrieve, EVALUATION_QUESTIONS


# ==========================================
# STEP 5.1: CONFIGURATION
# ==========================================

PROMPT_PATH = Path("prompts/system_prompt.md")

# Provisional threshold.
# We will calibrate this using the 15-question
# hallucination evaluation in Step 6.
MIN_SCORE = 0.15


# ==========================================
# STEP 5.2: LOAD STATIC SYSTEM PROMPT
# ==========================================

def load_system_prompt(path=PROMPT_PATH):
    """
    Load the static instructions from system_prompt.md.
    """

    with open(path, "r", encoding="utf-8") as file:
        return file.read()


# ==========================================
# STEP 5.3: BUILD PROMPT
# ==========================================

def build_prompt(query, chunks, history=None):
    """
    Build a prompt containing Goal, Context,
    Constraint, Format and Example sections.

    Retrieved policy chunks are placed before
    memory/history chunks.
    """

    system_prompt = load_system_prompt()

    context_parts = []

    # Add retrieved policy chunks.
    for chunk in chunks:

        policy_id = chunk.get("policy_id", "UNKNOWN")
        chunk_text = chunk.get("text", "")

        context_parts.append(
            f"[{policy_id}]\n{chunk_text}"
        )

    # Add conversation history or memory if supplied.
    if history:

        if isinstance(history, str):
            history_text = history

        else:
            history_text = "\n".join(
                str(item) for item in history
            )

        context_parts.append(
            f"[MEMORY]\n{history_text}"
        )

    # Mark insufficient context when no source is available.
    if not context_parts:
        context_text = "[INSUFFICIENT_CONTEXT]"

    else:
        context_text = "\n\n".join(context_parts)

    # Construct the complete prompt.
    prompt = f"""
Goal:
Answer the customer's question using the supplied policy
or memory context.

Question:
{query}

Context:
{context_text}

{system_prompt}
"""

    return prompt


# ==========================================
# STEP 5.4: DETERMINISTIC MOCK LLM
# ==========================================

def mock_llm(prompt):
    """
    Generate a deterministic answer using only the
    first context chunk.

    No network service or external LLM is called.
    """

    context_match = re.search(
    r"Context:\s*(.*?)\n##\s*Constraint\b",
    prompt,
    flags=re.DOTALL
)

    if not context_match:
        return "No policy found for this question."

    context = context_match.group(1).strip()

    # Refuse when the context is insufficient.
    if (
        not context
        or "[INSUFFICIENT_CONTEXT]" in context
    ):
        return "No policy found for this question."

    # Find the first source tag.
    source_match = re.search(
        r"^\[(P\d{2}|MEMORY)\]\s*$",
        context,
        flags=re.MULTILINE
    )

    if not source_match:
        return "No policy found for this question."

    source_tag = source_match.group(1)

    # Extract only the first context chunk.
    chunk_start = source_match.end()

    remaining_context = context[chunk_start:]

    next_source = re.search(
        r"^\[(P\d{2}|MEMORY)\]\s*$",
        remaining_context,
        flags=re.MULTILINE
    )

    if next_source:
        first_chunk = remaining_context[:next_source.start()]
    else:
        first_chunk = remaining_context

    # Remove the policy heading, if present.
    first_chunk = re.sub(
        r"^## P\d{2}\s*-\s*.*?(?:\n|$)",
        "",
        first_chunk.strip()
    )

    # Normalize whitespace.
    first_chunk = " ".join(first_chunk.split())

    if not first_chunk:
        return "No policy found for this question."

    # Keep the answer below 80 words.
    words = first_chunk.split()

    answer_text = " ".join(words[:70])

    # Append the source citation.
    return f"{answer_text} [{source_tag}]"


# ==========================================
# STEP 5.5: COMPLETE RAG ANSWER FUNCTION
# ==========================================

def answer(query):
    """
    Retrieve relevant policies, check the top-1
    similarity score and generate a grounded answer.

    Returns the answer, top score and retrieved results.
    """

    # Retrieve the top three policy chunks.
    retrieved_chunks = retrieve(query, k=3)

    if not retrieved_chunks:

        return {
            "query": query,
            "answer": "No policy found for this question.",
            "top_score": 0.0,
            "policy_id": None,
            "retrieved": []
        }

    # Get the highest similarity score.
    top_score = retrieved_chunks[0]["score"]

    top_policy_id = retrieved_chunks[0]["policy_id"]

    # Check whether the retrieved context is sufficient.
    if top_score >= MIN_SCORE:

        prompt_chunks = retrieved_chunks

    else:

        prompt_chunks = []

    # Build the prompt.
    prompt = build_prompt(
        query=query,
        chunks=prompt_chunks,
        history=None
    )

    # Generate deterministic answer.
    generated_answer = mock_llm(prompt)

    return {
        "query": query,
        "answer": generated_answer,
        "top_score": float(top_score),
        "policy_id": top_policy_id,
        "retrieved": retrieved_chunks
    }


def run_hallucination_check():

    out_of_scope_questions = [
        "What is the capital of Australia?",
        "Recommend a good laptop under 60000 rupees",
        "How do I invest in mutual funds?"
    ]

    print("\n" + "=" * 65)
    print("HALLUCINATION CHECK")
    print("=" * 65)

    print(f"\nConfidence threshold (MIN_SCORE): {MIN_SCORE}")

    correct_policy_answers = 0
    correctly_refused = 0
    incorrectly_refused = 0

    print("\n========== IN-SCOPE QUESTIONS ==========")

    for item in EVALUATION_QUESTIONS:

        query = item["query"]
        expected_policy = item["correct_policy"]

        result = answer(query)

        actual_answer = result["answer"]
        score = result["top_score"]

        correct = actual_answer.endswith(f"[{expected_policy}]")

        if correct:
            correct_policy_answers += 1

        if actual_answer == "No policy found for this question.":
            incorrectly_refused += 1

        print("\nQuestion:", query)
        print("Expected policy:", expected_policy)
        print("Retrieved policy:", result["policy_id"])
        print("Similarity score:", round(score, 4))
        print("Answer:", actual_answer)
        print("Correct:", correct)

    print("\n========== OUT-OF-SCOPE QUESTIONS ==========")

    for query in out_of_scope_questions:

        result = answer(query)

        actual_answer = result["answer"]
        score = result["top_score"]

        correct_refusal = (
            actual_answer == "No policy found for this question."
        )

        if correct_refusal:
            correctly_refused += 1

        print("\nQuestion:", query)
        print("Retrieved policy:", result["policy_id"])
        print("Similarity score:", round(score, 4))
        print("Answer:", actual_answer)
        print("Correctly refused:", correct_refusal)

    print("\n========== FINAL RESULTS ==========")

    print(
        f"Correct in-scope policy answers: "
        f"{correct_policy_answers}/12"
    )

    print(
        f"Incorrectly refused in-scope questions: "
        f"{incorrectly_refused}/12"
    )

    print(
        f"Correctly refused out-of-scope questions: "
        f"{correctly_refused}/3"
    )

    print("\nHallucination check completed.")

# ==========================================
# STEP 5.6: BASIC TESTS
# ==========================================

if __name__ == "__main__":

    test_queries = [
        "How long does a UPI refund take?",
        "Can I use two coupons together?",
        "What is the capital of Australia?"
    ]

    for query in test_queries:

        print("\n" + "=" * 60)
        print("QUESTION:", query)

        result = answer(query)

        print("Top similarity score:", round(result["top_score"], 4))
        print("Retrieved policy:", result["policy_id"])
        print("ANSWER:", result["answer"])

    # Verify deterministic behaviour.
    test_prompt = build_prompt(
        query="How long does a UPI refund take?",
        chunks=retrieve(
            "How long does a UPI refund take?",
            k=3
        )
    )

    first_output = mock_llm(test_prompt)
    second_output = mock_llm(test_prompt)

    assert first_output == second_output

    print("\nDeterministic mock LLM verification successful.")
    run_hallucination_check()