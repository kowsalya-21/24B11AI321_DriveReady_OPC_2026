# CampusKart AI - Day 6: LangGraph intent-routing workflow
# Google Colab install:
# !pip install -q --upgrade langchain langchain-core langchain-groq langgraph pydantic typing-extensions

import os
from typing import Literal
from typing_extensions import TypedDict
from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from langchain.agents import create_agent
from langchain.tools import tool
from langgraph.graph import StateGraph, START, END

# Load Groq API key from Colab Secrets or environment.
api_key = os.environ.get("GROQ_API_KEY")
if not api_key:
    try:
        from google.colab import userdata
        api_key = userdata.get("GROQ_API_KEY")
    except Exception:
        api_key = None
if not api_key:
    raise RuntimeError("Add GROQ_API_KEY in Colab Secrets and enable notebook access.")
os.environ["GROQ_API_KEY"] = api_key

llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0, api_key=api_key)
print("CampusKart LLM connected successfully!")

# 1. Workflow state and structured intent classifier.
class CampusKartState(TypedDict):
    message: str
    intent: str
    reply: str

class CampusKartIntent(BaseModel):
    intent: Literal["search", "coordinate", "other"] = Field(
        description=(
            "search = find/check product or demo order information; "
            "coordinate = draft a customer message or record an order update; "
            "other = greetings or unrelated messages"
        )
    )

classifier = llm.with_structured_output(CampusKartIntent)

# 2. Illustrative catalogue and demo orders (not live store data).
PRODUCTS = [
    {"product_id": "P-001", "product": "Notebook", "price": 60, "stock_status": "check with store"},
    {"product_id": "P-002", "product": "Blue pen", "price": 10, "stock_status": "check with store"},
    {"product_id": "P-003", "product": "Pencil", "price": 5, "stock_status": "check with store"},
    {"product_id": "P-004", "product": "Geometry box", "price": 120, "stock_status": "check with store"},
]
DEMO_ORDERS = [
    {"order_id": "DEMO-CK-001", "customer": "Demo Customer A", "product": "Notebook", "status": "processing"},
    {"order_id": "DEMO-CK-002", "customer": "Demo Customer B", "product": "Blue pen", "status": "ready"},
]
order_updates = []

@tool
def search_product(product_name: str) -> str:
    """Search the illustrative CampusKart product catalogue by product name."""
    matches = [p for p in PRODUCTS if p["product"].lower() == product_name.strip().lower()]
    return str(matches) if matches else "Product not found in the sample catalogue. Please check with the store."

@tool
def search_order(order_id: str) -> str:
    """Search illustrative demo orders using an order ID."""
    matches = [o for o in DEMO_ORDERS if o["order_id"].lower() == order_id.strip().lower()]
    return str(matches) if matches else "No matching demo order found."

@tool
def draft_customer_message(customer_name: str, purpose: str, due_date: str) -> str:
    """Draft a polite CampusKart customer message; it does not send it."""
    if not customer_name.strip() or not purpose.strip() or not due_date.strip():
        return "Please provide customer name, message purpose, and confirmed date."
    return (
        "Draft message (not sent):\\n"
        f"Hello {customer_name},\\n\\n"
        f"This is a friendly reminder regarding {purpose}.\\n"
        f"Date: {due_date}\\n\\nThank you!\\nCampusKart Team"
    )

@tool
def record_order_update(order_id: str, update: str) -> str:
    """Store a user-provided order update in temporary notebook memory."""
    if not order_id.strip() or not update.strip():
        return "Please provide both order ID and update."
    entry = {"order_id": order_id, "update": update}
    order_updates.append(entry)
    return f"Demo update recorded in temporary memory: {entry}"

# 3. Agent prompts.
SEARCH_PROMPT = """
You are CampusKart AI's Product and Order Search Assistant.
Use search_product or search_order to find sample information.
Ask for a product name or order ID if missing.
Only show information returned by the tools.
These are illustrative demo records, not live inventory or real customer orders.
Never invent stock availability or payment status. If no match is found, say so.
Keep responses concise.
"""

COORDINATE_PROMPT = """
You are CampusKart AI's Customer Coordination Assistant.
Help staff draft polite customer reminders and record order response updates.
Use tools when appropriate. Ask for missing information.
Never invent dates or order details.
Never claim a message was sent or an external tracker was updated.
Only record details explicitly supplied by the user.
Keep responses concise and professional.
"""

search_agent = create_agent(model=llm, tools=[search_product, search_order], system_prompt=SEARCH_PROMPT)
coordination_agent = create_agent(
    model=llm,
    tools=[draft_customer_message, record_order_update],
    system_prompt=COORDINATE_PROMPT
)

# 4. Workflow nodes.
def classify(state: CampusKartState) -> dict:
    message = state["message"].lower().strip()
    greetings = ["hello", "hi", "hey", "good morning", "good afternoon", "good evening"]
    if any(message == greeting or message.startswith(greeting + " ") for greeting in greetings):
        return {"intent": "other"}
    result = classifier.invoke(state["message"])
    return {"intent": result.intent}

def ask_agent(agent, message: str) -> str:
    result = agent.invoke({"messages": [{"role": "user", "content": message}]})
    return result["messages"][-1].content

def search_node(state: CampusKartState) -> dict:
    return {"reply": ask_agent(search_agent, state["message"])}

def coordinate_node(state: CampusKartState) -> dict:
    return {"reply": ask_agent(coordination_agent, state["message"])}

def other_node(state: CampusKartState) -> dict:
    return {
        "reply": (
            "Welcome to CampusKart AI! I can search sample product or order details, "
            "draft customer reminders, and record demo order updates. How can I help?"
        )
    }

# 5. Build and compile the LangGraph workflow.
def route(state: CampusKartState) -> str:
    return state["intent"]

builder = StateGraph(CampusKartState)
builder.add_node("classify", classify)
builder.add_node("search", search_node)
builder.add_node("coordinate", coordinate_node)
builder.add_node("other", other_node)
builder.add_edge(START, "classify")
builder.add_conditional_edges(
    "classify", route,
    {"search": "search", "coordinate": "coordinate", "other": "other"}
)
builder.add_edge("search", END)
builder.add_edge("coordinate", END)
builder.add_edge("other", END)
graph = builder.compile()
print("CampusKart workflow graph compiled successfully!")

# 6. Example workflow tests.
if __name__ == "__main__":
    tests = [
        "Find the Notebook product and show its listed price.",
        "Draft a reminder for Ananya about collecting her notebook order. Date: 5 December 2026",
        "Hello CampusKart!",
        "Record that DEMO-CK-001 customer asked for an order status follow-up.",
        "Find order DEMO-CK-002.",
    ]
    for message in tests:
        print("\\nUser:", message)
        result = graph.invoke({"message": message})
        print("Intent:", result["intent"])
        print("CampusKart:", result["reply"])
        print("-" * 50)
    print("\\nRecorded demo updates:", order_updates)

    # Optional visualization in Google Colab:
    # from IPython.display import Image, display
    # display(Image(graph.get_graph().draw_mermaid_png()))
