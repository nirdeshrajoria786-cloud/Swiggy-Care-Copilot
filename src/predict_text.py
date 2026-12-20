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
# STEP 3: LOAD MODEL AND EMBEDDING MODEL
# ==========================================

model = None
class_names = None
embedding_model = None


def load_ticket_model():

    global model, class_names, embedding_model

    if model is not None:
        return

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

    embedding_model = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    print("Ticket classification model loaded successfully.")


# ==========================================
# STEP 4: PREDICT TICKET CATEGORY
# ==========================================

def predict_ticket_category(ticket_text):

    load_ticket_model()

    cleaned_text = " ".join(
        clean_text(str(ticket_text))
    )

    embedding = embedding_model.encode(
        [cleaned_text],
        convert_to_numpy=True
    )

    ticket_tensor = torch.tensor(
        embedding,
        dtype=torch.float32
    ).to(device)

    with torch.no_grad():

        outputs = model(ticket_tensor)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        predicted_index = torch.argmax(
            probabilities,
            dim=1
        ).item()

        confidence = probabilities.max(
            dim=1
        ).values.item()

    predicted_category = class_names[predicted_index]

    return {
        "category": predicted_category,
        "confidence": round(float(confidence), 4)
    }


# ==========================================
# STEP 5: TEST THE FUNCTION
# ==========================================

if __name__ == "__main__":

    new_tickets = [
        "My refund has not arrived in my bank account.",
        "My food arrived cold and the taste was terrible.",
        "My delivery is running two hours late.",
        "I was charged twice for the same order.",
        "I cannot log into my Swiggy account.",
        "I ordered chicken but received paneer instead."
    ]

    print("\n========== TICKET PREDICTIONS ==========")

    for ticket in new_tickets:

        prediction = predict_ticket_category(ticket)

        print("\nCustomer Ticket:", ticket)
        print("Predicted Category:", prediction["category"])
        print("Confidence:", prediction["confidence"])