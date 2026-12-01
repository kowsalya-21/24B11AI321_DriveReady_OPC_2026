# Day 5 - CampusKart RAG Knowledge Assistant

**Drive Ready - AI Agents | One Person Company (OPC) Initiative**

## Objective
Adapt the Day 5 reference RAG exercise to CampusKart. The assistant retrieves facts from a CampusKart knowledge base using sentence embeddings and Chroma, then answers with a Groq-powered LangChain agent and conversation memory.

## CampusKart sample catalogue
| Product | Price |
|---|---:|
| Notebook | ₹60 |
| Blue pen | ₹10 |
| Pencil | ₹5 |
| Geometry box | ₹120 |
| College record book | ₹80 |

These are sample project facts. The knowledge base avoids guessing live stock, delivery slots, discounts, or customer payment/order status.

## Concepts implemented
1. Twenty CampusKart knowledge facts.
2. Hugging Face `all-MiniLM-L6-v2` sentence embeddings.
3. Chroma vector store and retriever (`k=4`).
4. `search_campuskart_faq` retrieval tool.
5. Groq LLM and LangChain agent.
6. LangGraph `InMemorySaver` conversation memory with separate customer threads.
7. Unknown-question guardrail tests.
8. Direct retrieval tests and overall pass-rate sign-off.

## Files
```text
Day-5/
├── task.py
└── README.md
```

## Setup (Google Colab recommended)
1. Install:
   ```python
   !pip install -q --upgrade langchain langchain-core langchain-groq langchain-chroma chromadb langchain-huggingface sentence-transformers langgraph pydantic
   ```
2. Add `GROQ_API_KEY` in Colab Secrets and allow notebook access.
3. Run `task.py`. The first embedding run may take time while the sentence-transformer model downloads.

The script creates a Chroma collection named `campuskart_faq` and recreates it on each run to avoid duplicate demo facts.

## Model note
The code uses `openai/gpt-oss-20b`, as in the supplied Day 5 file. If unavailable for your Groq account, change the model name to one enabled for your account.

## Important notes
- The knowledge base contains sample product and policy facts.
- It is not connected to live inventory or payment systems.
- `InMemorySaver` conversation memory is temporary and clears when the Python process ends.
- Do not add API keys or private customer information to GitHub.
