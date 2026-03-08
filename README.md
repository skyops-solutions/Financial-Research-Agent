# Financial Research Agent

AI-powered financial research assistant. Ingests financial documents (10-K filings, earnings reports), answers analyst-level questions using RAG + multi-step reasoning, and generates structured investment summaries — fully automated via a Telegram bot.

## Features

- **RAG pipeline** — semantic search over indexed financial documents (ChromaDB + sentence-transformers)
- **Multi-step reasoning** — Gemini-powered agent that plans, retrieves, searches, and synthesizes
- **SEC EDGAR integration** — auto-download any company's 10-K by ticker and year
- **Investment summaries** — `/summary COMPANY` generates a structured report
- **Side-by-side comparison** — `/compare AAPL NVDA` produces a metrics table + analyst verdict
- **Portfolio watchlist** — track tickers and receive a weekly digest every Monday

## Tech Stack

| Layer | Technology |
|---|---|
| LLM | Google Gemini (`gemini-2.5-flash`) |
| Vector DB | ChromaDB (local) |
| Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`) |
| PDF parsing | `pdfplumber`, `pymupdf` |
| Web search | Tavily API |
| Bot interface | `python-telegram-bot` |
| Storage | ChromaDB + SQLite |

## Setup

1. Copy `.env.example` to `.env` and fill in your API keys:
   ```
   GEMINI_API_KEY=...
   TELEGRAM_BOT_TOKEN=...
   TAVILY_API_KEY=...
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. (Optional) Index local PDF reports:
   ```bash
   python3 src/ingest.py --folder ./docs/reports
   ```

4. Start the bot:
   ```bash
   python3 src/main.py
   ```

## Bot Commands

| Command | Description |
|---|---|
| `/fetch AAPL 2024` | Download & index 10-K from SEC EDGAR |
| `/summary Apple` | Generate investment summary |
| `/compare AAPL NVDA` | Side-by-side financial comparison |
| `/companies` | List all indexed companies |
| `/watch AAPL` | Add ticker to your watchlist |
| `/unwatch AAPL` | Remove ticker from watchlist |
| `/watchlist` | Show your watchlist |
| `/digest` | Generate weekly digest now |
| `/clear` | Clear conversation history |

## Project Structure

```
src/
  agent.py        — multi-step reasoning agent
  ingest.py       — PDF parsing + embedding + ChromaDB
  retriever.py    — vector search
  edgar.py        — SEC EDGAR auto-fetcher
  report.py       — investment summary generator
  compare.py      — company comparison
  watchlist.py    — portfolio watchlist CRUD
  digest.py       — weekly digest generator
  memory.py       — SQLite conversation history
  bot.py          — Telegram bot interface
  tools/          — calculator, web search, RAG search
docs/reports/     — place PDF reports here for ingestion
data/             — ChromaDB + SQLite (auto-created, not committed)
```
