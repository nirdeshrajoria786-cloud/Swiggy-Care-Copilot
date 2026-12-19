
import re
import pandas as pd

from text import clean_text


# Step 1: Load the ticket dataset
df = pd.read_csv("data/raw/tickets.csv")

print("Total tickets:", len(df))


# Step 2: Define patterns to detect unwanted content
checks = {
    "URLs": r"https?://\S+|www\.\S+",
    "User mentions": r"@\w+",
    "Hashtags": r"#\w+",
    "Order references": r"order\s*#?\s*ord\d+",
    "Digits": r"\d",
    "Punctuation": r"[^a-z\s]"
}


# Step 3: Apply clean_text() to every ticket
cleaned_tickets = df["ticket_text"].apply(
    lambda text: " ".join(clean_text(str(text)))
)


# Step 4: Check for remaining unwanted content
print("\n========== TEXT CLEANING VALIDATION ==========")

for check_name, pattern in checks.items():

    violations = cleaned_tickets.apply(
        lambda text: bool(re.search(pattern, text))
    )

    count = violations.sum()

    print(f"{check_name}: {count} violations")


# Step 5: Display overall result
total_violations = sum(
    cleaned_tickets.apply(
        lambda text: any(
            re.search(pattern, text)
            for pattern in checks.values()
        )
    )
)

print("\nTotal tickets:", len(df))
print("Tickets containing unwanted content:", total_violations)

if total_violations == 0:
    print("\nSUCCESS: All 900 tickets passed text cleaning!")
else:
    print("\nWARNING: Some tickets need further cleaning.")
