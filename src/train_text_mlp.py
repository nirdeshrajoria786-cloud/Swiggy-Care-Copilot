
import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sentence_transformers import SentenceTransformer

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from text import clean_text


# ==========================================
# STEP 1: REPRODUCIBILITY
# ==========================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# ==========================================
# STEP 2: LOAD DATASET
# ==========================================

df = pd.read_csv("data/raw/tickets.csv")

print("\nDataset shape:", df.shape)


# ==========================================
# STEP 3: LIGHT TEXT CLEANING
# ==========================================

# Use clean_text(), NOT preprocess().
# This preserves the original word forms.

texts = df["ticket_text"].apply(
    lambda text: " ".join(clean_text(str(text)))
).tolist()

labels = df["category"].tolist()

print("Text cleaning completed.")


# ==========================================
# STEP 4: GENERATE SENTENCE EMBEDDINGS
# ==========================================

print("\n========== SENTENCE EMBEDDINGS ==========")

embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

embeddings = embedding_model.encode(
    texts,
    show_progress_bar=True,
    convert_to_numpy=True
)

print("Embedding matrix shape:", embeddings.shape)

assert embeddings.shape[1] == 384, (
    "Embedding dimension must be 384."
)

print("384-dimensional embedding assertion passed.")


# ==========================================
# STEP 5: ENCODE CLASS LABELS
# ==========================================

label_encoder = LabelEncoder()

y_encoded = label_encoder.fit_transform(labels)

class_names = label_encoder.classes_

print("\nClasses:", class_names.tolist())


# ==========================================
# STEP 6: STRATIFIED TRAIN-TEST SPLIT
# ==========================================

indices = np.arange(len(texts))

train_indices, test_indices = train_test_split(
    indices,
    test_size=0.20,
    random_state=42,
    stratify=y_encoded
)

X_train = embeddings[train_indices]
X_test = embeddings[test_indices]

y_train = y_encoded[train_indices]
y_test = y_encoded[test_indices]

print("\n========== DATA SPLIT ==========")

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))


# ==========================================
# STEP 7: CONVERT TO PYTORCH TENSORS
# ==========================================

X_train_tensor = torch.tensor(
    X_train,
    dtype=torch.float32
).to(device)

X_test_tensor = torch.tensor(
    X_test,
    dtype=torch.float32
).to(device)

y_train_tensor = torch.tensor(
    y_train,
    dtype=torch.long
).to(device)

y_test_tensor = torch.tensor(
    y_test,
    dtype=torch.long
).to(device)


# ==========================================
# STEP 8: DEFINE NEURAL NETWORK
# ==========================================

class TicketMLP(nn.Module):

    def __init__(self, input_dim, num_classes):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(input_dim, 128),

            nn.ReLU(),

            nn.Dropout(0.3),

            nn.Linear(128, 64),

            nn.ReLU(),

            nn.Dropout(0.2),

            nn.Linear(64, num_classes)

        )

    def forward(self, x):

        return self.network(x)


model = TicketMLP(
    input_dim=384,
    num_classes=len(class_names)
).to(device)


print("\nNeural network architecture:")
print(model)


# ==========================================
# STEP 9: LOSS AND OPTIMIZER
# ==========================================

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001,
    weight_decay=0.0001
)


# ==========================================
# STEP 10: TRAINING LOOP
# ==========================================

EPOCHS = 150

loss_history = []

print("\n========== MODEL TRAINING ==========")

for epoch in range(EPOCHS):

    model.train()

    # 1. Zero gradients
    optimizer.zero_grad()

    # 2. Forward pass
    outputs = model(X_train_tensor)

    # 3. Calculate loss
    loss = criterion(
        outputs,
        y_train_tensor
    )

    # 4. Backward pass
    loss.backward()

    # 5. Update weights
    optimizer.step()

    loss_history.append(loss.item())

    if (epoch + 1) % 10 == 0:

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}], "
            f"Loss: {loss.item():.6f}"
        )


# ==========================================
# STEP 11: MODEL EVALUATION
# ==========================================

model.eval()

with torch.no_grad():

    test_outputs = model(X_test_tensor)

    predictions = torch.argmax(
        test_outputs,
        dim=1
    ).cpu().numpy()


# ==========================================
# STEP 12: PERFORMANCE METRICS
# ==========================================

accuracy = accuracy_score(
    y_test,
    predictions
)

macro_f1 = f1_score(
    y_test,
    predictions,
    average="macro"
)

print("\n========== MODEL PERFORMANCE ==========")

print("Accuracy:", round(accuracy, 4))
print("Macro F1:", round(macro_f1, 4))


# ==========================================
# STEP 13: CLASSIFICATION REPORT
# ==========================================

print("\n========== CLASSIFICATION REPORT ==========")

print(
    classification_report(
        y_test,
        predictions,
        target_names=class_names,
        zero_division=0
    )
)


# ==========================================
# STEP 14: CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_test,
    predictions,
    labels=np.arange(len(class_names))
)

print("\n========== CONFUSION MATRIX ==========")

print("Category order:", class_names.tolist())

print(cm)


# ==========================================
# STEP 15: SAVE TRAINING LOSS
# ==========================================

os.makedirs("models", exist_ok=True)

loss_df = pd.DataFrame({
    "epoch": range(1, EPOCHS + 1),
    "training_loss": loss_history
})

loss_df.to_csv(
    "models/ticket_mlp_training_loss.csv",
    index=False
)


# ==========================================
# STEP 16: SAVE MODEL WEIGHTS
# ==========================================

model_path = "models/ticket_mlp_v1.pt"

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "input_dim": 384,
        "num_classes": len(class_names),
        "classes": class_names.tolist()
    },
    model_path
)

print("\nModel weights saved:", model_path)

print(
    "Training loss saved:",
    "models/ticket_mlp_training_loss.csv"
)
