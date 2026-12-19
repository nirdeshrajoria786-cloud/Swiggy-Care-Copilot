import torch
from torch import nn
from sentence_transformers import SentenceTransformer

from text import clean_text


# ==========================================
# STEP 1: DEVICE CONFIGURATION
# ==========================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# ==========================================
# STEP 2: DEFINE NEURAL NETWORK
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


# ==========================================
# STEP 3: LOAD TRAINED MODEL
# ==========================================

checkpoint = torch.load(
    "models/ticket_mlp_v1.pt",
    map_location=device
)

class_names = checkpoint["classes"]

model = TicketMLP(
    input_dim=checkpoint["input_dim"],
    num_classes=checkpoint["num_classes"]
).to(device)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("Trained model loaded successfully.")


# ==========================================
# STEP 4: LOAD SENTENCE TRANSFORMER
# ==========================================

embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)


# ==========================================
# STEP 5: DEFINE NEW CUSTOMER TICKETS
# ==========================================

new_tickets = [

    "My refund has not arrived in my bank account.",

    "My food arrived cold and the taste was terrible.",

    "My delivery is running two hours late.",

    "I was charged twice for the same order.",

    "I cannot log into my Swiggy account.",

    "I ordered chicken but received paneer instead."

]


# ==========================================
# STEP 6: CLEAN CUSTOMER TEXT
# ==========================================

cleaned_tickets = [

    " ".join(clean_text(str(ticket)))

    for ticket in new_tickets

]


# ==========================================
# STEP 7: GENERATE SENTENCE EMBEDDINGS
# ==========================================

embeddings = embedding_model.encode(
    cleaned_tickets,
    convert_to_numpy=True
)


# ==========================================
# STEP 8: CONVERT TO PYTORCH TENSOR
# ==========================================

ticket_tensor = torch.tensor(
    embeddings,
    dtype=torch.float32
).to(device)


# ==========================================
# STEP 9: PREDICT TICKET CATEGORIES
# ==========================================

with torch.no_grad():

    outputs = model(ticket_tensor)

    probabilities = torch.softmax(
        outputs,
        dim=1
    )

    predicted_indices = torch.argmax(
        probabilities,
        dim=1
    ).cpu().numpy()

    confidence_scores = probabilities.max(
        dim=1
    ).values.cpu().numpy()


# ==========================================
# STEP 10: DISPLAY PREDICTIONS
# ==========================================

print("\n========== TICKET PREDICTIONS ==========")

for ticket, index, confidence in zip(
    new_tickets,
    predicted_indices,
    confidence_scores
):

    predicted_category = class_names[index]

    print("\nCustomer Ticket:", ticket)

    print("Predicted Category:", predicted_category)

    print("Confidence:", round(float(confidence), 4))