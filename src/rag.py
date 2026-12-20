import re
import json
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity



# ==========================================
# STEP 1: LOAD POLICY DOCUMENT
# ==========================================

POLICY_PATH = "data/raw/policies.md"


def load_policies(path=POLICY_PATH):

    with open(path, "r", encoding="utf-8") as file:
        return file.read()


# ==========================================
# STEP 2: SECTION-BASED CHUNKING
# ==========================================

def section_chunker(text):

    sections = re.split(r"(?=^## P\d{2}\s*-)", text, flags=re.MULTILINE)

    chunks = []

    for section in sections:

        section = section.strip()

        if not section.startswith("## P"):
            continue

        match = re.match(r"## (P\d{2})\s*-", section)

        if match:

            policy_id = match.group(1)

            chunks.append({
                "chunk_id": policy_id,
                "policy_id": policy_id,
                "text": section
            })

    return chunks


# ==========================================
# STEP 3: FIXED-SIZE CHUNKING
# ==========================================

def fixed_size_chunker(text, chunk_size=200):

    chunks = []

    # Identify the starting and ending positions of policy sections
    matches = list(
        re.finditer(r"(?m)^## (P\d{2})\s*-", text)
    )

    policy_spans = []

    for i, match in enumerate(matches):

        start = match.start()

        if i + 1 < len(matches):
            end = matches[i + 1].start()
        else:
            end = len(text)

        policy_spans.append({
            "policy_id": match.group(1),
            "start": start,
            "end": end
        })

    # Create fixed-size chunks and map each to its
    # policy section using maximum character overlap
    for start in range(0, len(text), chunk_size):

        end = min(start + chunk_size, len(text))
        chunk_text = text[start:end]

        best_policy = None
        maximum_overlap = 0

        for policy in policy_spans:

            overlap = max(
                0,
                min(end, policy["end"]) -
                max(start, policy["start"])
            )

            if overlap > maximum_overlap:
                maximum_overlap = overlap
                best_policy = policy["policy_id"]

        chunks.append({
            "chunk_id": f"FIXED_{len(chunks) + 1:03d}",
            "policy_id": best_policy,
            "text": chunk_text
        })

    return chunks



# Load the same embedding model used in Part C
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")


def generate_embeddings(chunks):
    """
    Generate 384-dimensional embeddings for policy chunks.
    """

    texts = [chunk["text"] for chunk in chunks]

    embeddings = embedding_model.encode(
        texts,
        convert_to_numpy=True
    )

    # Verify embedding dimensions
    assert embeddings.shape[1] == 384

    return embeddings


def cosine_sim(a, b):
    """
    Calculate cosine similarity using dot product and vector magnitudes.
    """

    dot_product = np.dot(a, b)

    magnitude_a = np.linalg.norm(a)
    magnitude_b = np.linalg.norm(b)

    if magnitude_a == 0 or magnitude_b == 0:
        return 0.0

    return dot_product / (magnitude_a * magnitude_b)


def verify_cosine_similarity(embeddings):
    """
    Compare our cosine similarity implementation
    with sklearn on at least 20 vector pairs.
    """

    differences = []

    pair_count = 0

    for i in range(len(embeddings)):
        for j in range(i + 1, len(embeddings)):

            if pair_count >= 20:
                break

            manual_score = cosine_sim(
                embeddings[i],
                embeddings[j]
            )

            sklearn_score = cosine_similarity(
                embeddings[i].reshape(1, -1),
                embeddings[j].reshape(1, -1)
            )[0][0]

            difference = abs(manual_score - sklearn_score)

            differences.append(difference)

            pair_count += 1

        if pair_count >= 20:
            break

    largest_difference = max(differences)

    print("\n========== COSINE SIMILARITY VERIFICATION ==========")
    print("Vector pairs tested:", pair_count)
    print("Largest absolute difference:", largest_difference)

    assert largest_difference < 1e-6

    print("Verification successful: manual and sklearn results match.")


def save_policy_store(chunks, embeddings,
                      path="data/processed/policy_store.json"):
    """
    Save policy chunk IDs, original text and embeddings.
    """

    policy_store = []

    for chunk, vector in zip(chunks, embeddings):

        policy_store.append({
            "chunk_id": chunk["chunk_id"],
            "policy_id": chunk["policy_id"],
            "text": chunk["text"],
            "vector": vector.tolist()
        })

    with open(path, "w", encoding="utf-8") as file:
        json.dump(policy_store, file, indent=4)

    print(f"\nPolicy store saved successfully: {path}")


def retrieve(query, k=3, store=None):
    """
    Retrieve the top-k most relevant policy chunks
    using cosine similarity.
    """

    if store is None:
        with open(
            "data/processed/policy_store.json",
            "r",
            encoding="utf-8"
        ) as file:
            store = json.load(file)

    query_vector = embedding_model.encode(
        query,
        convert_to_numpy=True
    )

    results = []

    for chunk in store:

        stored_vector = np.array(chunk["vector"])

        score = cosine_sim(query_vector, stored_vector)

        results.append({
            "chunk_id": chunk["chunk_id"],
            "policy_id": chunk["policy_id"],
            "text": chunk["text"],
            "score": float(score)
        })

    results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return results[:k]


# ==========================================
# STEP 4: RETRIEVAL EVALUATION
# ==========================================

EVALUATION_QUESTIONS = [
    {
        "query": "My food reached after an hour, do I get anything for the wait?",
        "correct_policy": "P01"
    },
    {
        "query": "How long until the money is back in my bank account after cancelling?",
        "correct_policy": "P02"
    },
    {
        "query": "They forgot to include my raita",
        "correct_policy": "P03"
    },
    {
        "query": "The biryani was stone cold and soggy when it arrived",
        "correct_policy": "P04"
    },
    {
        "query": "Amount debited from my UPI but the order did not go through",
        "correct_policy": "P05"
    },
    {
        "query": "Can I pay by cash for a 3000 rupee order?",
        "correct_policy": "P06"
    },
    {
        "query": "I changed my mind right after placing the order, any charge?",
        "correct_policy": "P07"
    },
    {
        "query": "Can I use two coupons together?",
        "correct_policy": "P08"
    },
    {
        "query": "I got a new SIM and need to update my registered number",
        "correct_policy": "P09"
    },
    {
        "query": "The app freezes whenever I open the cart",
        "correct_policy": "P10"
    },
    {
        "query": "Do Gold members pay delivery fee on small orders?",
        "correct_policy": "P11"
    },
    {
        "query": "Nobody solved my issue for three days, who do I talk to?",
        "correct_policy": "P12"
    }
]


STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were",
    "do", "does", "did", "i", "my", "me", "you",
    "your", "we", "they", "it", "to", "for", "of",
    "in", "on", "at", "and", "or", "but", "after",
    "before", "with", "from", "how", "what", "who",
    "can", "could", "would", "should", "any", "get",
    "got", "have", "has", "had"
}


def keyword_retrieve(query, chunks, k=3):
    """
    Retrieve chunks using keyword overlap.
    """

    query_words = set(re.findall(r"\b\w+\b", query.lower()))
    query_words = query_words - STOPWORDS

    results = []

    for chunk in chunks:

        chunk_words = set(
            re.findall(r"\b\w+\b", chunk["text"].lower())
        )

        score = len(query_words.intersection(chunk_words))

        results.append({
            "chunk_id": chunk["chunk_id"],
            "policy_id": chunk.get("policy_id"),
            "text": chunk["text"],
            "score": score
        })

    results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return results[:k]


def semantic_retrieve(query, chunks, embeddings, k=3):
    """
    Retrieve top-k chunks using embedding similarity.
    """

    query_vector = embedding_model.encode(
        query,
        convert_to_numpy=True
    )

    results = []

    for chunk, vector in zip(chunks, embeddings):

        score = cosine_sim(query_vector, vector)

        results.append({
            "chunk_id": chunk["chunk_id"],
            "policy_id": chunk.get("policy_id"),
            "text": chunk["text"],
            "score": float(score)
        })

    results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return results[:k]


def evaluate_retrieval(section_chunks, fixed_chunks,
                       section_embeddings, fixed_embeddings):

    methods = {
        "Section-based": [],
        "Fixed-size": [],
        "Keyword-based": []
    }

    for question in EVALUATION_QUESTIONS:

        query = question["query"]
        correct_policy = question["correct_policy"]

        # Section-based semantic retrieval
        section_results = semantic_retrieve(
            query,
            section_chunks,
            section_embeddings,
            k=3
        )

        # Fixed-size semantic retrieval
        fixed_results = semantic_retrieve(
            query,
            fixed_chunks,
            fixed_embeddings,
            k=3
        )

        # Keyword-based retrieval
        keyword_results = keyword_retrieve(
            query,
            section_chunks,
            k=3
        )

        methods["Section-based"].append(
            (correct_policy, section_results)
        )

        methods["Fixed-size"].append(
            (correct_policy, fixed_results)
        )

        methods["Keyword-based"].append(
            (correct_policy, keyword_results)
        )

        print("\n" + "=" * 75)
        print("QUESTION:", query)
        print("EXPECTED POLICY:", correct_policy)
        print("\nSection-based top 3:")

        for result in section_results:
            print(
                result["policy_id"],
                round(result["score"], 4)
            )

        print("\nFixed-size top 3:")

        for result in fixed_results:
            print(
                result["policy_id"],
                round(result["score"], 4)
        )

        print("\nKeyword-based top 3:")

        for result in keyword_results:
            print(
                result["policy_id"],
                result["score"]
            )

        print(
            "Section-based:",
            section_results[0]["policy_id"]
        )

        print(
            "Fixed-size:",
            fixed_results[0]["policy_id"]
        )

        print(
            "Keyword-based:",
            keyword_results[0]["policy_id"]
        )

    # Calculate Hit@1 and Hit@3
    print("\n\n========== RETRIEVAL PERFORMANCE ==========")

    for method_name, evaluations in methods.items():

        hit_at_1 = 0
        hit_at_3 = 0

        for correct_policy, results in evaluations:

            predicted_policies = [
                result["policy_id"]
                for result in results
            ]

            if predicted_policies[0] == correct_policy:
                hit_at_1 += 1

            if correct_policy in predicted_policies:
                hit_at_3 += 1

        print(f"\nMethod: {method_name}")

        print(
            f"Hit@1: {hit_at_1}/12 "
            f"({hit_at_1 / 12 * 100:.2f}%)"
        )

        print(
            f"Hit@3: {hit_at_3}/12 "
            f"({hit_at_3 / 12 * 100:.2f}%)"
        )



# ==========================================
# STEP 4: TEST BOTH CHUNKERS
# ==========================================

if __name__ == "__main__":

    handbook = load_policies()

    section_chunks = section_chunker(handbook)
    fixed_chunks = fixed_size_chunker(handbook)

    print("\n========== CHUNKING SUMMARY ==========")
    print("Section chunks:", len(section_chunks))
    print("Fixed-size chunks:", len(fixed_chunks))

    # Generate embeddings for both chunking methods
    print("\nGenerating section embeddings...")

    section_embeddings = generate_embeddings(section_chunks)

    print("Section embedding shape:", section_embeddings.shape)

    print("\nGenerating fixed-size embeddings...")

    fixed_embeddings = generate_embeddings(fixed_chunks)

    print("Fixed-size embedding shape:", fixed_embeddings.shape)

    # Verify cosine similarity implementation
    verify_cosine_similarity(section_embeddings)

    # Save section-based policy embeddings
    save_policy_store(
        section_chunks,
        section_embeddings
    )

    # Test semantic retrieval
    test_query = "My food arrived one hour late. Do I get compensation?"

    retrieved_results = retrieve(test_query, k=3)

    print("\n========== POLICY RETRIEVAL TEST ==========")
    print("Query:", test_query)

    for result in retrieved_results:

        print("\nPolicy ID:", result["policy_id"])
        print("Similarity Score:", round(result["score"], 4))
        print("Text:", result["text"][:200], "...")


    # Step 4: Evaluate retrieval methods

    evaluate_retrieval(
        section_chunks,
        fixed_chunks,
        section_embeddings,
        fixed_embeddings
    )

