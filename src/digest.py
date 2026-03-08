"""
Weekly digest generator.

For each ticker in the user's watchlist:
  - Find indexed documents for that ticker in ChromaDB
  - Pull key metrics (revenue, net income, key highlights)
  - Ask Gemini to summarise in 3-4 bullet points

Final output is one message per user ready to send via Telegram.
"""
import os
from datetime import date

import google.generativeai as genai
from dotenv import load_dotenv

from src.retriever import retrieve

load_dotenv()

genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

_DIGEST_QUERIES = [
    "total revenue net revenue annual",
    "net income profit loss",
    "year over year revenue growth highlights",
    "key business segments performance",
]


def _find_company_name(ticker: str) -> str:
    """Return the company name stored in ChromaDB for this ticker, or the ticker itself."""
    chunks = retrieve("revenue", score_threshold=0.0)
    ticker_lower = ticker.lower()
    for c in chunks:
        if ticker_lower in c.get("filename", "").lower():
            name = c.get("company", "")
            if name:
                return name
    return ticker


def _collect_context(ticker: str) -> tuple[str, str, str]:
    """
    Gather context chunks for a ticker.
    Returns (company_name, latest_doc_label, context_text).
    """
    company_name = _find_company_name(ticker)
    all_chunks = []
    seen = set()

    # Try by company name filter first
    for query in _DIGEST_QUERIES:
        for chunk in retrieve(query, company=company_name, score_threshold=0.0):
            key = (chunk["filename"], chunk["page"])
            if key not in seen:
                seen.add(key)
                all_chunks.append(chunk)

    # Fallback: filename match
    if not all_chunks:
        ticker_lower = ticker.lower()
        for query in _DIGEST_QUERIES:
            for chunk in retrieve(query, score_threshold=0.0):
                if ticker_lower in chunk.get("filename", "").lower():
                    key = (chunk["filename"], chunk["page"])
                    if key not in seen:
                        seen.add(key)
                        all_chunks.append(chunk)

    if not all_chunks:
        return company_name, "", ""

    # Find latest doc label (e.g. "10-K 2024")
    doc_labels = {
        f"{c.get('doc_type', '10-K')} {c.get('year', '')}" for c in all_chunks
    }
    latest_doc = sorted(doc_labels, reverse=True)[0]

    context = "\n\n---\n\n".join(
        f"[{c['filename']}, p.{c['page']}]\n{c['text']}" for c in all_chunks
    )
    return company_name, latest_doc, context


def _summarise_ticker(ticker: str, company_name: str, latest_doc: str, context: str) -> str:
    """Ask Gemini for a 3-4 bullet digest for one company."""
    system = (
        "You are a financial analyst writing a brief weekly digest entry. "
        "Using ONLY the provided context, write exactly 3-4 bullet points covering: "
        "revenue figure, net income or profit, one key highlight or trend. "
        "Be concise. Start each bullet with '- '. "
        "If data is missing write 'N/A'. Do not use markdown headers."
    )
    prompt = (
        f"Company: {company_name} ({ticker})\n"
        f"Document: {latest_doc}\n\n"
        f"CONTEXT:\n{context}"
    )
    model = genai.GenerativeModel(model_name=MODEL, system_instruction=system)
    response = model.generate_content(prompt)
    return response.text.strip()


def generate_digest(tickers: list[str]) -> str:
    """
    Generate a weekly digest for a list of tickers.

    Args:
        tickers: list of ticker symbols (e.g. ["AAPL", "NVDA"])

    Returns:
        Formatted digest string ready to send via Telegram.
    """
    today = date.today().strftime("%d %B %Y")
    lines = [f"Weekly Financial Digest - {today}\n"]

    for ticker in tickers:
        company_name, latest_doc, context = _collect_context(ticker)

        if not context:
            lines.append(
                f"{company_name} ({ticker})\n"
                f"  No indexed documents found. Use /fetch {ticker} YEAR to add data.\n"
            )
            continue

        try:
            bullets = _summarise_ticker(ticker, company_name, latest_doc, context)
        except Exception as e:
            bullets = f"  Error generating summary: {e}"

        lines.append(
            f"{company_name} ({ticker})\n"
            f"Latest doc: {latest_doc}\n"
            f"{bullets}\n"
        )

    return "\n".join(lines).strip()
