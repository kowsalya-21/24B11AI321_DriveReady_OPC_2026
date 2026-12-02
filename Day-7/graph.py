from typing import TypedDict
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt

from tools import llm, save_order_request


class StationeryOrder(BaseModel):
    """Structured stationery order extracted from the customer's message."""
    customer_name: str = Field(description="Customer's full name")
    contact: str = Field(description="Phone number or email supplied by the customer")
    items: list[str] = Field(description="Stationery product names requested")
    quantities: list[int] = Field(description="Quantity for each requested item, in the same order as items", min_length=1)
    estimated_total: float = Field(description="Estimated order total in Indian rupees based only on prices explicitly supplied; use 0 if no prices were supplied", ge=0)
    fulfilment_method: str = Field(description="Pickup or delivery, as requested by the customer")
    notes: str = Field(description="Additional instructions, or 'None'")


class CampusKartState(TypedDict, total=False):
    message: str
    order: dict
    approved: bool
    reply: str


extractor = llm.with_structured_output(StationeryOrder)


def planning_and_sales(state: CampusKartState) -> dict:
    """Extract the order details; this step does not save or confirm an order."""
    order = extractor.invoke(state["message"])
    return {"order": order.model_dump()}


def owner_approval(state: CampusKartState) -> dict:
    """Pause for the shop owner's decision before recording an order."""
    decision = interrupt({
        "question": "Approve this stationery order request?",
        "order": state["order"],
    })
    approved = str(decision).strip().lower() in {"yes", "y", "approve", "approved"}
    return {"approved": approved}


def operations(state: CampusKartState) -> dict:
    """Save the order request only after the owner approves it."""
    order = state["order"]
    save_order_request(order)
    return {
        "reply": (
            f"Your stationery order request for {', '.join(order['items'])} has been recorded. "
            "The CampusKart team can now follow up. This is not a stock, payment or delivery confirmation."
        )
    }


def decline(state: CampusKartState) -> dict:
    return {
        "reply": (
            "The order request was not approved, so CampusKart did not save it. "
            "No stock reservation, payment or delivery has been confirmed."
        )
    }


def route_after_approval(state: CampusKartState) -> str:
    return "operations" if state["approved"] else "decline"


builder = StateGraph(CampusKartState)
builder.add_node("planning_and_sales", planning_and_sales)
builder.add_node("owner_approval", owner_approval)
builder.add_node("operations", operations)
builder.add_node("decline", decline)

builder.add_edge(START, "planning_and_sales")
builder.add_edge("planning_and_sales", "owner_approval")
builder.add_conditional_edges(
    "owner_approval",
    route_after_approval,
    {"operations": "operations", "decline": "decline"},
)
builder.add_edge("operations", END)
builder.add_edge("decline", END)

graph = builder.compile(checkpointer=InMemorySaver())
