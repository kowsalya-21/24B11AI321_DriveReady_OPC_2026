# CampusKart AI - Day 4: Structured order extraction and Google Sheets tools
# Google Colab setup:
# !pip install -q --upgrade langchain langchain-core langchain-google-genai gspread pydantic

import os
from typing import Literal, Optional
from google.colab import userdata, auth
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

api_key = userdata.get("GOOGLE_API_KEY")
if not api_key:
    raise RuntimeError("Add GOOGLE_API_KEY to Colab Secrets and enable notebook access.")
os.environ["GOOGLE_API_KEY"] = api_key

llm = ChatGoogleGenerativeAI(model="gemini-3.8-flash", temperature=0.2, google_api_key=api_key)
print("CampusKart AI connected to Gemini!")

# Google Sheets authentication. Create your own blank sheet and paste its ID below.
auth.authenticate_user()
import gspread
from google.auth import default
credentials, _ = default()
gc = gspread.authorize(credentials)

SHEET_ID = "PASTE_YOUR_GOOGLE_SHEET_ID_HERE"
if SHEET_ID == "PASTE_YOUR_GOOGLE_SHEET_ID_HERE":
    raise ValueError("Replace SHEET_ID with your own CampusKart Google Sheet ID.")

spreadsheet = gc.open_by_key(SHEET_ID)
worksheet = spreadsheet.sheet1
HEADERS = [
    "order_id", "customer_name", "product", "quantity",
    "order_status", "payment_status", "requested_date", "notes"
]
if not worksheet.get_all_values():
    worksheet.append_row(HEADERS)
print("Connected to CampusKart order sheet:", spreadsheet.url)

# Fictional sample orders for demonstrating search; not real customer records.
ORDERS = {
    "CK-101": {
        "order_id": "CK-101", "customer_name": "Ananya", "product": "Notebook",
        "quantity": 3, "order_status": "processing", "payment_status": "pending",
        "requested_date": "2026-12-05"
    },
    "CK-102": {
        "order_id": "CK-102", "customer_name": "Rahul", "product": "Blue pen",
        "quantity": 5, "order_status": "ready", "payment_status": "paid",
        "requested_date": "2026-12-04"
    },
    "CK-103": {
        "order_id": "CK-103", "customer_name": "Meera", "product": "Geometry box",
        "quantity": 1, "order_status": "confirmed", "payment_status": "pending",
        "requested_date": "2026-12-06"
    },
}

class OrderRecord(BaseModel):
    customer_name: Optional[str] = Field(default=None, description="Customer name")
    product: Optional[str] = Field(default=None, description="Stationery product")
    quantity: Optional[int] = Field(default=None, description="Number of units")
    requested_date: Optional[str] = Field(default=None, description="Requested date")
    order_status: Literal["new", "confirmed", "unknown"] = "unknown"
    payment_status: Literal["paid", "pending", "unknown"] = "unknown"
    notes: Optional[str] = Field(default=None, description="Other details stated by customer")

print("Pydantic OrderRecord model ready!")

from langchain.tools import tool

@tool
def search_order(order_id: str) -> str:
    """Search illustrative CampusKart order details using an order ID."""
    order = ORDERS.get(order_id.strip().upper())
    return str(order) if order else "Order not found. Please verify the order ID."

@tool
def draft_order_message(customer_name: str, product: str, message_type: str,
                        requested_date: str = "Not provided") -> str:
    """Draft a polite customer message; this tool does not send it."""
    if not customer_name.strip() or not product.strip() or not message_type.strip():
        return "Please provide customer name, product, and message type."
    return (
        f"Hello {customer_name},\\n\\nGreetings from CampusKart!\\n"
        f"This is a friendly update regarding your {product} order.\\n"
        f"Message: {message_type}\\nRequested date: {requested_date}\\n\\n"
        "Please contact us if you have questions.\\nCampusKart Team"
    )

@tool
def log_order_update(order_id: str, customer_name: str, product: str,
                     quantity: int, order_status: str, payment_status: str,
                     requested_date: str, notes: str = "") -> str:
    """Append a user-confirmed order update to the CampusKart Google Sheet."""
    allowed_order = {"new", "confirmed", "processing", "ready", "completed", "cancelled", "unknown"}
    allowed_payment = {"paid", "pending", "failed", "unknown"}
    if order_status not in allowed_order or payment_status not in allowed_payment:
        return "Invalid order or payment status."
    try:
        worksheet.append_row([
            order_id, customer_name, product, quantity, order_status,
            payment_status, requested_date, notes
        ])
        return f"Order update saved for {order_id}."
    except Exception as error:
        return f"Could not save order update: {error}"

print("CampusKart tools:", search_order.name, draft_order_message.name, log_order_update.name)

# Extract structured order information from natural-language messages.
structured_llm = llm.with_structured_output(OrderRecord)
customer_messages = [
    "Hi, I am Ananya. I need 3 notebooks on 5 December. Payment is pending.",
    "Hello, Rahul here. I ordered 5 blue pens. I have paid already.",
    "I am Meera. I want one geometry box, but I have not paid yet.",
    "This is Kiran. I need 2 college record books next Monday."
]
for message in customer_messages:
    print("\\nOriginal message:", message)
    try:
        record = structured_llm.invoke(
            "Extract only details explicitly stated. Do not guess missing values.\\n" + message
        )
        print("Structured record:", record.model_dump())
    except Exception as error:
        print("Could not extract record:", error)

from langchain.agents import create_agent
SYSTEM = """
You are CampusKart AI, a helpful stationery-store order assistant.
Use search_order to find a demo order, draft_order_message to prepare a message,
and log_order_update to save a user-confirmed update.
Never invent order IDs, customer details, quantities, dates, or payment status.
Ask for missing information. Never assume payment is completed.
Do not save updates unless the user requests it; ask confirmation before important changes.
The message tool only drafts text; it does not send WhatsApp messages.
Be polite, concise, and clear.
"""
agent = create_agent(
    model=llm,
    tools=[search_order, draft_order_message, log_order_update],
    system_prompt=SYSTEM
)
print("CampusKart AI Agent created successfully!")

conversation_history = []
last_result = None
def chat(message: str) -> str:
    global conversation_history, last_result
    last_result = agent.invoke({
        "messages": conversation_history + [{"role": "user", "content": message}]
    })
    conversation_history = last_result["messages"]
    return conversation_history[-1].content

if __name__ == "__main__":
    print(chat("Find order CK-101 and show its current status."))
    print(chat("Draft a polite reminder to Ananya about her notebook order."))
    print(chat("Find order CK-102 and tell me its payment status."))
