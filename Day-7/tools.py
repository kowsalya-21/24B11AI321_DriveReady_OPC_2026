import csv
import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    raise RuntimeError(
        "GROQ_API_KEY is missing. Add your key to the local .env file. "
        "Never upload .env to GitHub."
    )

llm = ChatGroq(
    model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"),
    temperature=0.2,
    max_retries=3,
)

DATA_FILE = Path("data/stationery_orders.csv")
FIELDS = [
    "customer_name", "contact", "items", "quantities",
    "estimated_total", "fulfilment_method", "notes"
]


def save_order_request(order: dict, path: Path = DATA_FILE) -> None:
    """Append one shop-owner-approved stationery order request to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists()
    row = dict(order)
    row["items"] = "; ".join(row.get("items", []))
    row["quantities"] = "; ".join(str(q) for q in row.get("quantities", []))

    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)
