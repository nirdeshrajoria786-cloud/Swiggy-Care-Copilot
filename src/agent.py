import re
import json

from tools import (
    lookup_order,
    refund_risk_tool,
    ticket_classification_tool,
    policy_answer_tool
)

from memory import ConversationMemory


# ==========================================
# STEP 1: AGENT CONFIGURATION
# ==========================================

class SwiggyCareAgent:

    def __init__(self, session_id="default"):

        self.memory = ConversationMemory(session_id)


    # ======================================
    # STEP 2: EXTRACT ORDER ID
    # ======================================

    def extract_order_id(self, message):

        # Check current message first
        match = re.search(
            r"ORD\d{6}",
            message,
            flags=re.IGNORECASE
        )

        if match:
            return match.group(0).upper()

        # If not found, check conversation history
        history = self.memory.get_context()

        match = re.search(
            r"ORD\d{6}",
            history,
            flags=re.IGNORECASE
        )

        if match:
            return match.group(0).upper()

        return None


    # ======================================
    # STEP 3: SELECT TOOL
    # ======================================

    def select_tool(self, message):

        message_lower = message.lower()

        order_id = self.extract_order_id(message)

        # 1. Refund risk requests
        if any(keyword in message_lower for keyword in [
            "refund risk",
            "risk score",
            "refund probability",
            "high risk"
        ]):
            if order_id:
                return "refund_risk"

        # 2. Ticket classification requests
        if any(keyword in message_lower for keyword in [
            "classify",
            "categorize",
            "ticket category",
            "complaint category"
        ]):
            return "ticket_classification"

        # 3. Explicit policy or compensation questions
        if any(keyword in message_lower for keyword in [
            "compensation",
            "compensate",
            "policy",
            "eligible",
            "wallet credit"
        ]):
            return "policy_answer"

        # 4. Order lookup requests
        if order_id and any(keyword in message_lower for keyword in [
            "order",
            "arrived",
            "late",
            "delivered",
            "delivery",
            "status",
            "details"
        ]):
            return "order_lookup"

        # 5. Default: policy question
        return "policy_answer"


    # ======================================
    # STEP 4: EXECUTE SELECTED TOOL
    # ======================================

    def execute_tool(self, tool_name, message):

        order_id = self.extract_order_id(message)

        if tool_name == "refund_risk":

            if not order_id:
                return {
                    "success": False,
                    "message": "Please provide an order ID."
                }

            return refund_risk_tool(order_id)

        elif tool_name == "order_lookup":

            if not order_id:
                return {
                    "success": False,
                    "message": "Please provide an order ID."
                }

            return lookup_order(order_id)

        elif tool_name == "ticket_classification":

            return ticket_classification_tool(message)

        elif tool_name == "policy_answer":

            return policy_answer_tool(message)

        return {
            "success": False,
            "message": "No suitable tool found."
        }


    # ======================================
    # STEP 5: PROCESS CUSTOMER MESSAGE
    # ======================================

    def process_message(self, message):

        # Save customer message
        self.memory.add_message(
            "user",
            message
        )

        # Select appropriate tool
        selected_tool = self.select_tool(message)

        # Execute selected tool
        result = self.execute_tool(
            selected_tool,
            message
        )

        # Format response
        response = {
            "selected_tool": selected_tool,
            "result": result
        }

        # Save assistant response
        self.memory.add_message(
            "assistant",
            json.dumps(response, ensure_ascii=False, default=str)
        )

        return response


# ==========================================
# STEP 6: TEST THE AGENT
# ==========================================

if __name__ == "__main__":

    agent = SwiggyCareAgent(
        session_id="agent_test"
    )

    test_messages = [

        "My order ORD001627 arrived late.",

        "What is the refund risk for this order?",

        "Classify this complaint: My food arrived cold.",

        "What compensation is available for late delivery?"
    ]

    for message in test_messages:

        print("\n====================================")

        print("CUSTOMER:", message)

        result = agent.process_message(message)

        print("\nSELECTED TOOL:")
        print(result["selected_tool"])

        print("\nAGENT RESPONSE:")
        print(json.dumps(
            result["result"],
            indent=4,
            ensure_ascii=False,
            default=str
        ))