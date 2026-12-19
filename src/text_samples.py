import pandas as pd

from text import clean_text, preprocess


# Load ticket dataset
df = pd.read_csv("data/raw/tickets.csv")

# Select five actual tickets
samples = df["ticket_text"].head(5)

print("========== FIVE TEXT CLEANING EXAMPLES ==========")

for i, original in enumerate(samples, start=1):

    cleaned = " ".join(clean_text(original))
    processed = " ".join(preprocess(original))

    print(f"\nExample {i}")
    print("Original:", original)
    print("Cleaned:", cleaned)
    print("Preprocessed:", processed)

    