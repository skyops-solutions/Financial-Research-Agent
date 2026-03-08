# Project Specs

## Goal

AI agent that acts as a junior financial analyst.
Users upload PDF financial reports (10-K, earnings calls, annual reports).
The agent answers complex questions, compares companies,
and generates structured investment summaries —
using RAG over documents + multi-step reasoning + real-time web search.

---

## What This Project Does

### 1. Document Ingestion (RAG Pipeline)
- User drops PDF files into `/docs/reports/`
- `ingest.py` parses each PDF page by page
- Text is split into chunks (500 tokens, 50 token overlap)
- Each chunk is embedded via `sentence-transformers`
  (model: `all-MiniLM-L6-v2`)
- Stored in ChromaDB with metadata:
  - `company`, `doc_type` (10-K / earnings / annual),
    `year`, `page`, `filename`
- Deduplication: skip already-indexed files

### 2. Multi-Step Reasoning Agent
For every user question the agent runs this loop:
```
User Question
     ↓
Step 1: PLAN — decompose into 2–4 sub-questions
     ↓
Step 2: RETRIEVE — RAG search for each sub-question
     ↓
Step 3: EVALUATE — is retrieved context sufficient?
   YES → go to Step 5
   NO  → Step 4
     ↓
Step 4: SEARCH — Tavily web search for missing data
     ↓
Step 5: CALCULATE — run calculator tool if numbers needed
     ↓
Step 6: SYNTHESIZE — combine into final answer
     ↓
Step 7: CITE — add [Source: filename, p.X] to every claim
```

The agent uses Gemini as the brain at every step.
Each step is a separate Gemini API call with a focused prompt.

### 3. MCP-Style Tools

The agent has 3 tools available:

**Tool 1: `rag_search(query, company=None, year=None)`**
- Searches ChromaDB vector store
- Returns top-5 relevant chunks with metadata
- Optional filters: company name, year

**Tool 2: `web_search(query)`**
- Calls Tavily Search API
- Used when document context is insufficient
- Returns top-3 results with URL + snippet

**Tool 3: `calculator(expression)`**
- Evaluates math expressions safely
- Used for: growth rates, ratios, margins, YoY changes
- Example: `calculator("(125.3 - 98.7) / 98.7 * 100")`

### 4. Conversation Memory
- Every conversation saved to SQLite
- Agent has access to last 10 messages for context
- Memory is per-user (Telegram user ID)
- Users can clear memory with `/clear` command

### 5. Investment Summary Generator
Command: `/summary COMPANY_NAME`

Agent generates a structured report:
```
## [Company Name] — Investment Summary
**Period:** [year from documents]

### Financial Highlights
- Revenue: $X  (YoY: +X%)
- Net Income: $X  (YoY: +X%)
- EPS: $X
- Gross Margin: X%

### Key Risks
1. ...
2. ...
3. ...

### Key Opportunities
1. ...
2. ...
3. ...

### Analyst Verdict
[2–3 sentence summary of overall financial health]

Sources: [list of documents used]
```

### 6. Telegram Bot Interface
Commands:
- `/start` — welcome message + instructions
- `/upload` — instructions to add PDF to `/docs/reports/`
- `/companies` — list all indexed companies
- `/summary TICKER` — generate investment summary
- `/clear` — clear conversation memory
- Any text message → agent answers using RAG + tools

Every answer includes:
- The answer itself
- Citations: `[Source: apple_10k_2024.pdf, p.14]`
- Confidence indicator: `[High / Medium / Low]`
  based on how much retrieved context supported the answer

---

## Data Flow
```
PDF Upload → ingest.py → ChromaDB (vectors) + SQLite (metadata)
                                    ↓
User Question (Telegram) → Agent → PLAN → RETRIEVE → EVALUATE
                                              ↓
                                    SEARCH (if needed)
                                              ↓
                                    CALCULATE (if needed)
                                              ↓
                                    SYNTHESIZE → Answer + Citations
```

---

## Configuration (via .env)
```
GEMINI_API_KEY=
TELEGRAM_BOT_TOKEN=
TELEGRAM_ADMIN_CHAT_ID=
TAVILY_API_KEY=

CHROMA_DB_PATH=./data/chroma
SQLITE_DB_PATH=./data/memory.db
REPORTS_FOLDER=./docs/reports

EMBEDDING_MODEL=all-MiniLM-L6-v2
CHUNK_SIZE=500
CHUNK_OVERLAP=50
TOP_K_RESULTS=5
SCORE_THRESHOLD=0.65
```

---

## Phases

- **Phase 1:** RAG pipeline + multi-step agent + 3 tools +
  memory + Telegram bot + summary generator (current)
- **Phase 2:** Company comparison agent
  (`/compare AAPL MSFT` → side-by-side analysis)
- **Phase 3:** Automatic PDF fetching from SEC EDGAR by ticker
- **Phase 4:** Portfolio tracker — monitor multiple companies,
  weekly digest via Telegram

---

## Out of Scope (Phase 1)

- No stock price data or trading signals
- No auto-fetching PDFs (manual upload only)
- No web dashboard
- No multi-user authentication
- No fine-tuning (Phase 1 uses base Claude only)