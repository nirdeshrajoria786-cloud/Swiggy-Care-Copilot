import pandas as pd

from nltk.stem import PorterStemmer, WordNetLemmatizer
from text import clean_text


# Initialize both techniques
stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()


# Load ticket dataset
df = pd.read_csv("data/raw/tickets.csv")


# Collect unique words from all tickets
all_words = set()

for ticket in df["ticket_text"]:
    all_words.update(clean_text(str(ticket)))


# Compare stemming and lemmatization
differences = []

for word in sorted(all_words):

    stemmed = stemmer.stem(word)
    lemmatized = lemmatizer.lemmatize(word, pos="v")

    if stemmed != lemmatized:
        differences.append((word, stemmed, lemmatized))


# Display three examples
print("========== STEMMING VS LEMMATIZATION ==========")

for word, stemmed, lemmatized in differences[:3]:

    print(f"\nOriginal word: {word}")
    print(f"Porter stemming: {stemmed}")
    print(f"Lemmatization: {lemmatized}")