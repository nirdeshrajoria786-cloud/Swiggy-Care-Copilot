import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

from text import preprocess


# ==========================================
# STEP 1: LOAD DATASET
# ==========================================

df = pd.read_csv("data/raw/tickets.csv")

print("Dataset shape:", df.shape)


# ==========================================
# STEP 2: PREPROCESS TICKET TEXT
# ==========================================

X = df["ticket_text"].apply(
    lambda text: " ".join(preprocess(str(text)))
)

y = df["category"]

print("\nPreprocessing completed.")


# ==========================================
# STEP 3: TRAIN-TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\n========== DATA SPLIT ==========")

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

print("\nTraining class distribution:")
print(y_train.value_counts().sort_index())

print("\nTesting class distribution:")
print(y_test.value_counts().sort_index())


# ==========================================
# STEP 4: BUILD TF-IDF + LOGISTIC REGRESSION
# ==========================================

text_pipeline = Pipeline([

    (
        "tfidf",
        TfidfVectorizer()
    ),

    (
        "classifier",
        LogisticRegression(
            max_iter=1000,
            random_state=42
        )
    )

])


# ==========================================
# STEP 5: TRAIN MODEL
# ==========================================

print("\n========== MODEL TRAINING ==========")

text_pipeline.fit(X_train, y_train)

print("Logistic Regression training completed.")


# ==========================================
# STEP 6: PREDICTIONS
# ==========================================

y_pred = text_pipeline.predict(X_test)


# ==========================================
# STEP 7: MODEL EVALUATION
# ==========================================

accuracy = accuracy_score(y_test, y_pred)

macro_f1 = f1_score(
    y_test,
    y_pred,
    average="macro"
)

print("\n========== MODEL PERFORMANCE ==========")

print("Accuracy:", round(accuracy, 4))
print("Macro F1:", round(macro_f1, 4))


# ==========================================
# STEP 8: CLASSIFICATION REPORT
# ==========================================

print("\n========== CLASSIFICATION REPORT ==========")

print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)


# ==========================================
# STEP 9: CONFUSION MATRIX
# ==========================================

labels = sorted(y.unique())

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=labels
)

print("\n========== CONFUSION MATRIX ==========")

print("Category order:", labels)
print(cm)


# ==========================================
# STEP 10: SAVE TRAINED MODEL
# ==========================================

os.makedirs("models", exist_ok=True)

model_path = "models/ticket_tfidf_v1.pkl"

joblib.dump(text_pipeline, model_path)

print("\nModel saved successfully:", model_path)