
import numpy as np
import pandas as pd
import math

from collections import Counter
from sklearn.feature_extraction.text import (
    CountVectorizer,
    TfidfVectorizer
)

from text import preprocess


# ==========================================
# STEP 1: LOAD TICKET DATASET
# ==========================================

df = pd.read_csv("data/raw/tickets.csv")

print("Total tickets:", len(df))


# ==========================================
# STEP 2: PREPROCESS TICKET TEXT
# ==========================================

corpus = df["ticket_text"].apply(
    lambda text: " ".join(preprocess(str(text)))
).tolist()

print("Preprocessing completed.")


# ==========================================
# STEP 3: BAG OF WORDS
# ==========================================

bow_vectorizer = CountVectorizer()

bow_matrix = bow_vectorizer.fit_transform(corpus)

bow_vocabulary = bow_vectorizer.get_feature_names_out()

bow_zeros = bow_matrix.shape[0] * bow_matrix.shape[1] - bow_matrix.count_nonzero()

bow_sparsity = (bow_zeros / (bow_matrix.shape[0] * bow_matrix.shape[1])) * 100

print("\n========== BAG OF WORDS ==========")

print("Vocabulary size:", len(bow_vocabulary))
print("Matrix shape:", bow_matrix.shape)
print("Zero cells:", bow_zeros)
print("Sparsity (%):", round(bow_sparsity, 2))


# ==========================================
# STEP 4: TF-IDF
# ==========================================

tfidf_vectorizer = TfidfVectorizer()

tfidf_matrix = tfidf_vectorizer.fit_transform(corpus)

tfidf_vocabulary = tfidf_vectorizer.get_feature_names_out()

tfidf_zeros = tfidf_matrix.shape[0] * tfidf_matrix.shape[1] - tfidf_matrix.count_nonzero()

tfidf_sparsity = (tfidf_zeros / (tfidf_matrix.shape[0] * tfidf_matrix.shape[1])) * 100

print("\n========== TF-IDF ==========")

print("Vocabulary size:", len(tfidf_vocabulary))
print("Matrix shape:", tfidf_matrix.shape)
print("Zero cells:", tfidf_zeros)
print("Sparsity (%):", round(tfidf_sparsity, 2))


# ==========================================
# STEP 5: MANUAL TF-IDF FUNCTION
# ==========================================

def tfidf_manual(corpus, doc_index, term):

    # Select the required document
    document = corpus[doc_index]

    # Tokenize the document
    tokens = document.split()

    # Calculate Term Frequency
    term_count = tokens.count(term)

    total_terms = len(tokens)

    if total_terms == 0:
        return 0.0

    tf = term_count / total_terms

    # Calculate Document Frequency
    document_frequency = sum(
        1 for doc in corpus
        if term in doc.split()
    )

    if document_frequency == 0:
        return 0.0

    # Calculate Inverse Document Frequency
    idf = math.log(len(corpus) / document_frequency)

    # Calculate TF-IDF
    return tf * idf


# ==========================================
# STEP 6: MANUAL TF-IDF CALCULATION
# ==========================================

doc_index = 0
term = "refund"

document_tokens = corpus[doc_index].split()

if term not in document_tokens:

    print("\nTerm 'refund' is absent from this ticket.")

    # Find an available term
    term = document_tokens[0]

document_frequency = sum(
    1 for doc in corpus
    if term in doc.split()
)

tf = document_tokens.count(term) / len(document_tokens)

idf = math.log(len(corpus) / document_frequency)

manual_score = tfidf_manual(corpus, doc_index, term)

print("\n========== MANUAL TF-IDF ==========")

print("Ticket index:", doc_index)
print("Ticket ID:", df.iloc[doc_index]["ticket_id"])
print("Preprocessed ticket:", corpus[doc_index])

print("\nSelected term:", term)
print("Term frequency:", tf)
print("Document frequency:", document_frequency)
print("Total documents:", len(corpus))
print("Inverse document frequency:", idf)
print("Manual TF-IDF score:", manual_score)


# ==========================================
# STEP 7: FIVE HIGHEST-SCORING TERMS
# ==========================================

term_scores = {}

for word in set(document_tokens):

    term_scores[word] = tfidf_manual(
        corpus,
        doc_index,
        word
    )

top_five = sorted(
    term_scores.items(),
    key=lambda item: item[1],
    reverse=True
)[:5]

print("\n========== TOP FIVE TERMS ==========")

for word, score in top_five:

    print(f"{word}: {score:.6f}")

# ==========================================
# STEP 8: TICKET CLASS DISTRIBUTION
# ==========================================

print("\n========== TICKET CLASS DISTRIBUTION ==========")

class_counts = df["category"].value_counts().sort_index()

print(class_counts)

print("\nClass percentages:")

class_percentages = (
    df["category"].value_counts(normalize=True).sort_index() * 100
)

print(class_percentages.round(2))