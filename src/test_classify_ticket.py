from text import classify_ticket

ticket = "My food arrived cold and spilled."

category, confidence = classify_ticket(ticket)

print("\n========== TICKET CLASSIFICATION TEST ==========")
print("Ticket:", ticket)
print("Predicted category:", category)
print("Confidence:", confidence)