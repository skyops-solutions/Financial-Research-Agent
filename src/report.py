"""Investment summary generator — called by /summary TICKER command."""
import os

import google.generativeai as genai
from dotenv import load_dotenv

from src.tools.rag_search import rag_search

load_dotenv()

genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
MODEL = "gemini-2.5-flash"

SUMMARY_QUERIES = [
    "revenue net income earnings per share",
    "gross margin operating margin profit",
    "operating cash flow free cash flow",
    "year over year growth financial highlights",
    "key risks challenges headwinds",
    "key opportunities growth drivers",
    "overall financial health outlook",
]


def _collect_context(company: str) -> tuple[list[dict], str]:
    all_chunks = []
    seen = set()
    for query in SUMMARY_QUERIES:
        chunks = rag_search(query, company=company)
        for c in chunks:
            key = (c["filename"], c["page"])
            if key not in seen:
                seen.add(key)
                all_chunks.append(c)

    context = "\n\n---\n\n".join(
        f"[{c['filename']}, p.{c['page']}]\n{c['text']}" for c in all_chunks
    )
    return all_chunks, context


def generate_summary(company: str) -> str:
    """
    Generate a structured investment summary for the given company name.
    Returns formatted markdown text.
    """
    chunks, context = _collect_context(company)

    if not chunks:
        return (
            f"No documents found for **{company}**. "
            "Please index the company's financial reports first using `ingest.py`."
        )

    sources = sorted({c["filename"] for c in chunks})
    years = sorted({c["year"] for c in chunks if c.get("year")})
    period = ", ".join(years) if years else "unknown period"

    system = (
        "You are a senior financial analyst. Using ONLY the provided document context, "
        "generate a structured investment summary in this exact format:\n\n"
        "## [Company Name] — Investment Summary\n"
        "**Period:** [year from documents]\n\n"
        "### Financial Highlights\n"
        "- Revenue: $X  (YoY: +X%)\n"
        "- Net Income: $X  (YoY: +X%)\n"
        "- EPS: $X\n"
        "- Gross Margin: X%\n"
        "- Operating Cash Flow: $X\n\n"
        "### Key Risks\n"
        "1. ...\n"
        "2. ...\n"
        "3. ...\n\n"
        "### Key Opportunities\n"
        "1. ...\n"
        "2. ...\n"
        "3. ...\n\n"
        "### Analyst Verdict\n"
        "[2–3 sentence summary of overall financial health]\n\n"
        "Sources: [list filenames]\n\n"
        "Fill in every section from the context. "
        "If a specific number is not in the context, write 'N/A'. "
        "Do not invent numbers."
    )

    prompt = (
        f"Company: {company}\n"
        f"Period: {period}\n"
        f"Available sources: {', '.join(sources)}\n\n"
        f"Document context:\n{context}"
    )

    model = genai.GenerativeModel(model_name=MODEL, system_instruction=system)
    response = model.generate_content(prompt)
    return response.text.strip()
