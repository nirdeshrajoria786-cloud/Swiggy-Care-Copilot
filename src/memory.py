import json
import os
from datetime import datetime


# ==========================================
# STEP 1: MEMORY CONFIGURATION
# ==========================================

MEMORY_DIR = "data/processed/memory"

os.makedirs(MEMORY_DIR, exist_ok=True)


# ==========================================
# STEP 2: CONVERSATION MEMORY CLASS
# ==========================================

class ConversationMemory:

    def __init__(self, session_id="default"):

        self.session_id = str(session_id)

        self.memory_path = os.path.join(
            MEMORY_DIR,
            f"{self.session_id}.json"
        )

        self.history = []

        self.load_memory()


    # ======================================
    # STEP 3: LOAD EXISTING MEMORY
    # ======================================

    def load_memory(self):

        if os.path.exists(self.memory_path):

            with open(
                self.memory_path,
                "r",
                encoding="utf-8"
            ) as file:

                self.history = json.load(file)

        else:

            self.history = []


    # ======================================
    # STEP 4: SAVE MEMORY
    # ======================================

    def save_memory(self):

        with open(
            self.memory_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                self.history,
                file,
                indent=4,
                ensure_ascii=False
            )


    # ======================================
    # STEP 5: ADD MESSAGE TO MEMORY
    # ======================================

    def add_message(self, role, content):

        message = {
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat()
        }

        self.history.append(message)

        self.save_memory()


    # ======================================
    # STEP 6: RETRIEVE CONVERSATION HISTORY
    # ======================================

    def get_history(self):

        return self.history


    # ======================================
    # STEP 7: FORMAT MEMORY FOR THE AGENT
    # ======================================

    def get_context(self):

        if not self.history:
            return ""

        context = []

        for message in self.history:

            context.append(
                f"{message['role']}: {message['content']}"
            )

        return "\n".join(context)


    # ======================================
    # STEP 8: CLEAR CONVERSATION MEMORY
    # ======================================

    def clear_memory(self):

        self.history = []

        self.save_memory()


# ==========================================
# STEP 9: TEST CONVERSATION MEMORY
# ==========================================

if __name__ == "__main__":

    memory = ConversationMemory(
        session_id="test_customer"
    )

    memory.clear_memory()

    memory.add_message(
        "user",
        "My order ORD001627 arrived late."
    )

    memory.add_message(
        "assistant",
        "I can check the delivery details for you."
    )

    memory.add_message(
        "user",
        "What is the refund risk for this order?"
    )

    print("\n========== CONVERSATION HISTORY ==========")

    print(memory.get_history())

    print("\n========== MEMORY CONTEXT ==========")

    print(memory.get_context())

    print("\nMemory saved successfully.")