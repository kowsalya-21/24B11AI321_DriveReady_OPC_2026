# CampusKart — AI Stationery Order Assistant

CampusKart is a Day 7 multi-agent workshop project adapted for a stationery shop. It follows the supplied Eventora project's VS Code structure and human-approval workflow.

## What this version does

1. A customer describes a stationery order in natural language.
2. The Planning & Sales step uses Groq structured output to extract the order details.
3. LangGraph pauses at `interrupt()` and presents the request to the shop owner.
4. If the owner answers **yes**, the Operations step records the approved request in `data/stationery_orders.csv`.
5. If the owner answers **no**, the decline step responds politely and does not save the request.

**Important:** approval records an order request only. It does not confirm product stock, reserve items, accept payment, or arrange delivery. The model must not invent prices or stock availability.

## Project structure

```text
CampusKart/
├── app.py
├── graph.py
├── tools.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── data/
│   └── (stationery_orders.csv is created after approval)
└── tests/
    └── test.csv
```

## Setup on Windows (VS Code)

Open the CampusKart folder in VS Code, then open Terminal:

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your own Groq API key:

```env
GROQ_API_KEY=your_actual_key
GROQ_MODEL=openai/gpt-oss-20b
```

Do not share `.env` or upload it to GitHub. If a real API key was accidentally shared, revoke it and create a new key.

## Run

```powershell
python app.py
```

Example customer message (the contact and order details below are fictional):

```text
My name is Ananya, my phone number is 9876543210. I need 3 notebooks,
5 blue pens and 1 geometry box. I will pick them up from the shop.
Please add a note that I need the order by Friday.
```

The terminal displays the extracted request and asks the shop owner to enter `yes` or `no`.

## Test both approval paths

- **YES path:** approve an order and confirm that one row is added to `data/stationery_orders.csv`.
- **NO path:** reject another order and confirm that no new row is added.
- **No invented price:** provide an order without prices and check that the model does not invent a total; it should return `0` for the estimated total.
- **Incomplete details:** try a message without the required customer/contact/item details. The extraction may fail; provide the missing information when prompted.

## Day 7 concepts covered

- Colab-to-VS-Code project layout
- `.venv`, `requirements.txt`, `.env`, `.gitignore`
- Splitting work by role and permissions
- Pydantic structured hand-off
- LangGraph shared state
- Checkpointer and `thread_id`
- Human-in-the-loop approval using `interrupt()` and `Command(resume=...)`
- Separate Operations and Decline paths

## Current limitations

- This is a workshop MVP, not a production order-management system.
- `InMemorySaver` keeps checkpoints in memory only; a process restart loses paused runs.
- Approved requests are saved locally as CSV, not in a database.
- Live inventory, product catalogue lookup, real price calculation, payments, customer login, notifications and delivery tracking are not implemented.
- The order total is not a verified quote. No price is assumed when the customer has not supplied one.

## Before production

Add authentication and role-based access, database-backed storage and checkpoints, server-side validation, audit logs, verified inventory and pricing, payment/order integrations, and privacy/security controls.
