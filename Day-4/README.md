# Day 4 - CampusKart Structured Order Assistant

**Drive Ready - AI Agents | One Person Company (OPC) Initiative**

## Objective
Adapt the Day 4 reference task to CampusKart, a stationery store. This task demonstrates Gemini, Google Sheets integration, Pydantic structured output, LangChain tools, and an AI agent for order coordination.

## CampusKart sample catalogue
| Product | Sample price |
|---|---:|
| Notebook | ₹60 |
| Blue pen | ₹10 |
| Pencil | ₹5 |
| Geometry box | ₹120 |
| College record book | ₹80 |

The order records in the script are fictional examples, not real customer data.

## Concepts implemented
1. Gemini connection using `ChatGoogleGenerativeAI`.
2. Google account authentication and Google Sheets connection.
3. Pydantic `OrderRecord` for structured order extraction.
4. `search_order` tool for finding a demo order.
5. `draft_order_message` tool for preparing (not sending) a customer message.
6. `log_order_update` tool for appending a user-confirmed update to Google Sheets.
7. LangChain agent with the three tools and conversation history.

## Files
```text
Day-4/
├── task.py
└── README.md
```

## Setup (Google Colab recommended)
1. Install:
   ```python
   !pip install -q --upgrade langchain langchain-core langchain-google-genai gspread pydantic
   ```
2. Add `GOOGLE_API_KEY` in Colab Secrets and allow notebook access.
3. Create your own blank Google Sheet for CampusKart orders.
4. Copy its ID from the URL (between `/d/` and `/edit`) and replace `PASTE_YOUR_GOOGLE_SHEET_ID_HERE` in `task.py`.
5. Run the script and complete Google account authentication.

The header row is added automatically if the sheet is empty. The demo order records are in-memory examples; only an agent call to the logging tool appends a row.

## Important notes
- Use your own Google Sheet; do not use another person's private Sheet ID.
- Confirm details before saving order updates.
- The message tool drafts text; it does not send messages.
- Do not commit API keys or private customer information to GitHub.
- The reference model name is `gemini-3.8-flash`. If unavailable to your API key, select an enabled Gemini model and update the model setting.
