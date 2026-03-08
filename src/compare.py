"""
Company comparison agent — called by /compare COMPANY1 COMPANY2.

Pulls key metrics for each company from ChromaDB and asks Gemini
to produce a side-by-side table + analyst verdict.
"""
import os

import google.generativeai as genai
from dotenv import load_dotenv

from src.retriever import retrieve

load_dotenv()

genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

COMPARISON_QUERIES = [
    "total revenue net revenue annual",
    "net income profit loss",
    "earnings per share EPS diluted",
    "gross margin gross profit percentage",
    "operating cash flow free cash flow",
    "year over year revenue growth",
]


def _collect_context(company: str) -> tuple[list[dict], str]:
    all_chunks = []
    seen = set()
    ticker_lower = company.lower()

    # Try exact company name filter with relaxed threshold
    for query in COMPARISON_QUERIES:
        chunks = retrieve(query, company=company, score_threshold=0.0)
        for c in chunks:
            key = (c["filename"], c["page"])
            if key not in seen:
                seen.add(key)
                all_chunks.append(c)

    # Fallback: no filter, match by filename containing ticker string
    if not all_chunks:
        for query in COMPARISON_QUERIES:
            chunks = retrieve(query, score_threshold=0.0)
            for c in chunks:
                if ticker_lower in c.get("filename", "").lower():
                    key = (c["filename"], c["page"])
                    if key not in seen:
                        seen.add(key)
                        all_chunks.append(c)

    context = "\n\n---\n\n".join(
        f"[{c['filename']}, p.{c['page']}]\n{c['text']}" for c in all_chunks
    )
    return all_chunks, context


def compare_companies(company_a: str, company_b: str) -> str:
    """
    Generate a side-by-side comparison of two companies.
    Returns plain text formatted for Telegram.
    """
    chunks_a, context_a = _collect_context(company_a)
    chunks_b, context_b = _collect_context(company_b)

    missing = []
    if not chunks_a:
        missing.append(company_a)
    if not chunks_b:
        missing.append(company_b)
    if missing:
        names = " and ".join(missing)
        return (
            f"No documents found for {names}. "
            "Please index their financial reports first using ingest.py."
        )

    system = (
        "You are a senior financial analyst. "
        "Using ONLY the provided document context for each company, "
        "generate a comparison report in this exact format:\n\n"
        "COMPANY COMPARISON: [Company A] vs [Company B]\n\n"
        "METRICS TABLE\n"
        "Metric          | [Company A]  | [Company B]\n"
        "----------------|--------------|-------------\n"
        "Revenue         | $X           | $X\n"
        "Net Income      | $X           | $X\n"
        "EPS (diluted)   | $X           | $X\n"
        "Gross Margin    | X%           | X%\n"
        "Op. Cash Flow   | $X           | $X\n"
        "YoY Rev Growth  | +X%          | +X%\n\n"
        "STRENGTHS\n"
        "[Company A]:\n"
        "- ...\n"
        "- ...\n\n"
        "[Company B]:\n"
        "- ...\n"
        "- ...\n\n"
        "ANALYST VERDICT\n"
        "[2-3 sentences comparing overall financial health and which looks stronger and why]\n\n"
        "Sources: [list all filenames used]\n\n"
        "Rules:\n"
        "- Use ONLY numbers from the provided context. Write N/A if not found.\n"
        "- Do not invent or estimate figures.\n"
        "- Keep the table aligned in plain text (no markdown)."
    )

    prompt = (
        f"=== {company_a.upper()} CONTEXT ===\n{context_a}\n\n"
        f"=== {company_b.upper()} CONTEXT ===\n{context_b}"
    )

    model = genai.GenerativeModel(model_name=MODEL, system_instruction=system)
    response = model.generate_content(prompt)
    return response.text.strip()
