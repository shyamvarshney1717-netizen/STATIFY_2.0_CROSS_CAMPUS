# STATIFY_2.0_CROSS_CAMPUS
**Team Name:** CROSS CAMPUS
**Team Members:** Shyam Varshney, Krish Varshney, Ansh Gupta, Shivang Kanodia
---
## Week 1: GenAI Financial Analyst Chatbot
An LLM-powered financial assistant that fetches **real-time stock prices** and
aggregates **live market news** for any company. The chatbot uses an
open-source model from **Hugging Face** for natural language reasoning and
two custom LangChain tools:
1. `get_stock_price` — real-time quotes via `yfinance`.
2. `search_company_news` — latest headlines via **DuckDuckGo Search**.
### Architecture
```
┌────────────┐    user query    ┌───────────────────────┐
│  Week1.py  │ ───────────────► │  HuggingFace LLM      │
└────────────┘                  │  (agent w/ tools)     │
       ▲                        └──────────┬────────────┘
       │                                   │ tool_call
       │                                   ▼
       │                        ┌──────────────────────┐
       │                        │      tool.py         │
       │                        │  - get_stock_price   │
       │                        │  - search_company_news│
       │                        └──────────┬───────────┘
       │                                   │ validated I/O
       │                                   ▼
       │                        ┌──────────────────────┐
       └───── final answer ─────│      schema.py       │
                                │  Pydantic models     │
                                └──────────────────────┘
```
- **`Week1.py`** initializes the HF LLM, binds the tools, and starts an
  interactive chat loop.
- **`tool.py`** houses the two LangChain-compatible tools.
- **`schema.py`** defines Pydantic input/output models for both tools.
### Setup
```bash
# 1. Clone
git clone https://github.com/<your-org>/STATIFY_2.0_CROSS_CAMPUS.git
cd STATIFY_2.0_CROSS_CAMPUS
# 2. Create virtual env
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
# 3. Install deps
pip install -r requirements.txt
# 4. Configure environment
cp .env.example .env
# then edit .env and paste your HuggingFace token
#   HF_TOKEN=hf_xxx...
# 5. Run
python Week1.py
```
Ask things like:
- `What is the current price of RELIANCE.NS?`
- `Give me the latest news on Tesla.`
- `Analyze AAPL — price and top headlines.`
---
# Week 2: Multi-Agent Financial Analyst & Risk Auditor
A stateful multi-agent workflow built with **LangGraph** that combines
**RAG over a local Chroma DB** with an **agentic loop** that can revert
to the Data Fetcher when breaking news contradicts the technical picture.
### Architecture & Workflow
```
                ┌────────────────────────┐
                │   User query           │
                │   (e.g. RELIANCE.NS)   │
                └───────────┬────────────┘
                            ▼
          ┌────────────────────────────────────┐
          │  Node 1: Data Fetcher              │
          │  yfinance (price + 14-day RSI)     │
          │  DuckDuckGo (latest headlines)     │
          └───────────┬────────────────────────┘
                      ▼
          ┌────────────────────────────────────┐
          │  Node 2: Technical Analyst (RAG)   │
          │  Cross-refs metrics with Chroma DB │
          │  → preliminary BUY / SELL / HOLD   │
          └───────────┬────────────────────────┘
                      ▼
          ┌────────────────────────────────────┐
          │  Node 3: Risk Auditor              │
          │  Compares technicals vs. news      │
          └───────────┬────────────────────────┘
                      │
     ┌────────────────┴────────────────┐
     │                                 │
 Alignment                   Contradiction!
     │                       needs_more_data = True
     ▼                                 │
 Persist to SQLite                     └──► loop back to Node 1
 Return final report                        (deeper news search)
```
The Risk Auditor holds a **max_reverts** counter in state so the graph
never enters an infinite cycle: after 2 reverts it forces a final report
with a caveat.
### Persistent Chat Memory
All conversations and every approved final report are stored in
`chat_history.db` (SQLite). The file is **gitignored**; only the code
that connects to it is committed.
### Offline Setup for RAG
1. Download the **Zerodha Varsity — Technical Analysis** PDF from
   <https://zerodha.com/varsity/module/technical-analysis/> and place it
   in a folder named `data/` at the repo root:
   ```
   data/
     technical-analysis.pdf
   ```
2. On the first run of `Agent.py` the script will:
   - load every PDF in `data/`,
   - chunk it (RecursiveCharacterTextSplitter, size 1000, overlap 150),
   - embed with `sentence-transformers/all-MiniLM-L6-v2`,
   - persist the vector store into `chroma_db/` (also gitignored).
   Subsequent runs re-use the persisted store.
### Run
```bash
pip install -r requirements.txt
cp .env.example .env         # add HF_TOKEN
python Agent.py
```
Sample queries:
- `Analyze RELIANCE.NS`
- `Analyze TSLA`
- `Analyze INFY.NS`
### Files added in Week 2
| File           | Purpose                                                          |
| -------------- | ---------------------------------------------------------------- |
| `Agent.py`     | LangGraph pipeline entry point (Fetcher → Analyst → Auditor)     |
| `tools2.py`    | Updated data fetcher, RSI calculator, Chroma DB RAG query tool   |
| `schema2.py`   | Pydantic state models + `needs_more_data` routing flag           |
| `data/`        | Offline reference PDFs (Zerodha Varsity Technical Analysis)      |
| `chroma_db/`   | Local vector store (auto-generated, gitignored)                  |
| `chat_history.db` | SQLite persistent memory (auto-generated, gitignored)         |
---
## License
Educational project — Statify 2.0.