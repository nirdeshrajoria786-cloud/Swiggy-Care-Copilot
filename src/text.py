import re
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

stemmer = PorterStemmer()

def clean_text(s):

    # Step 1: Convert text to lowercase
    s = s.lower()

    # Step 2: Remove web addresses
    s = re.sub(r"https?://\S+|www\.\S+", "", s)

    # Step 3: Remove order references
    s = re.sub(r"order\s*#?\s*ord\d+", "", s)

    # Step 4: Remove user mentions
    s = re.sub(r"@\w+", "", s)

    # Step 5: Remove hashtags
    s = re.sub(r"#\w+", "", s)

    # Step 6: Remove punctuation and digits
    s = re.sub(r"[^a-z\s]", " ", s)

    # Step 7: Tokenize into words
    tokens = s.split()

    return tokens


def preprocess(s):

    # Step 1: Clean and tokenize the text
    tokens = clean_text(s)

    # Step 2: Remove stop words
    tokens = [
        word for word in tokens
        if word not in ENGLISH_STOP_WORDS
    ]

    # Step 3: Apply stemming
    tokens = [
        stemmer.stem(word)
        for word in tokens
    ]

    return tokens

if __name__ == "__main__":

    sample = "MY ORDER IS VERY LATE!!! Please help @support #worstservice order #ORD000123 https://help.example.com"

    cleaned = clean_text(sample)

    print("Original Text:")
    print(sample)

    print("\nCleaned Tokens:")
    print(cleaned)

    print("\nCleaned Text:")
    print(" ".join(cleaned))

    processed = preprocess(sample)

    print("\nPreprocessed Tokens:")
    print(processed)

    print("\nPreprocessed Text:")
    print(" ".join(processed))

def classify_ticket(text):
    """
    Classify a customer support ticket.

    Returns:
        tuple: (predicted_category, confidence)
    """

    from predict_text import predict_ticket_category

    result = predict_ticket_category(text)

    return result["category"], result["confidence"]