"""
SEC EDGAR auto-fetcher.

Flow:
  ticker + year
    → resolve CIK from SEC company_tickers.json
    → find 10-K filing for that year in submissions API
    → download primary document (HTML)
    → extract text, chunk, embed, store in ChromaDB
"""
import hashlib
import os
import time

import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv

load_dotenv()

# SEC requires a User-Agent header identifying your app
_USER_AGENT = os.getenv("SEC_USER_AGENT", "FinancialResearchAgent admin@example.com")
_HEADERS = {"User-Agent": _USER_AGENT, "Accept-Encoding": "gzip, deflate"}

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 500))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 50))


# ---------------------------------------------------------------------------
# Helpers — reuse ingest internals
# ---------------------------------------------------------------------------

def _chunk_text(text: str) -> list:
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + CHUNK_SIZE
        chunk = " ".join(words[start:end])
        if chunk.strip():
            chunks.append(chunk)
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


def _chunk_id(filename: str, page: int, idx: int) -> str:
    raw = f"{filename}::p{page}::c{idx}"
    return hashlib.md5(raw.encode()).hexdigest()


def _get_collection():
    import chromadb
    from chromadb.utils import embedding_functions
    db_path = os.getenv("CHROMA_DB_PATH", "./data/chroma")
    model_name = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    client = chromadb.PersistentClient(path=db_path)
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=model_name)
    return client.get_or_create_collection("financial_docs", embedding_function=ef)


def _already_indexed(collection, filename: str) -> bool:
    result = collection.get(where={"filename": filename}, limit=1)
    return len(result["ids"]) > 0


def _get(url: str, timeout: int = 20) -> requests.Response:
    """HTTP GET with rate-limit pause (SEC allows 10 req/s)."""
    time.sleep(0.15)
    resp = requests.get(url, headers=_HEADERS, timeout=timeout)
    resp.raise_for_status()
    return resp


# ---------------------------------------------------------------------------
# SEC EDGAR API
# ---------------------------------------------------------------------------

def _ticker_to_cik(ticker: str) -> str:
    """Resolve ticker symbol to SEC CIK number."""
    url = "https://www.sec.gov/files/company_tickers.json"
    data = _get(url).json()
    ticker_upper = ticker.upper()
    for entry in data.values():
        if entry["ticker"].upper() == ticker_upper:
            return str(entry["cik_str"])
    raise ValueError(f"Ticker '{ticker}' not found in SEC EDGAR. Check the ticker symbol.")


def _find_10k_filing(cik: str, year: int) -> dict:
    """
    Find the 10-K filing for the given fiscal year.
    SEC fiscal years: a 2024 10-K is typically filed in late 2024 or early 2025.
    """
    cik_padded = cik.zfill(10)
    url = f"https://data.sec.gov/submissions/CIK{cik_padded}.json"
    data = _get(url).json()

    entity_name = data.get("name", "")

    recent = data["filings"]["recent"]
    forms = recent["form"]
    dates = recent["filingDate"]
    accessions = recent["accessionNumber"]
    primary_docs = recent["primaryDocument"]

    # Match 10-K filings where the filing date year is `year` or `year+1`
    candidates = []
    for i, form in enumerate(forms):
        if form == "10-K":
            filing_year = int(dates[i][:4])
            if filing_year in (year, year + 1):
                candidates.append({
                    "accession": accessions[i],
                    "date": dates[i],
                    "primary_doc": primary_docs[i],
                    "cik": cik,
                    "entity_name": entity_name,
                })

    if not candidates:
        raise ValueError(
            f"No 10-K filing found for year {year}. "
            "Try a different year or check SEC EDGAR manually."
        )

    # Return the most recent candidate
    candidates.sort(key=lambda x: x["date"], reverse=True)
    return candidates[0]


def _download_text(cik: str, accession: str, primary_doc: str) -> str:
    """Download the primary filing document and extract plain text."""
    accession_clean = accession.replace("-", "")
    url = (
        f"https://www.sec.gov/Archives/edgar/data/"
        f"{cik}/{accession_clean}/{primary_doc}"
    )
    resp = _get(url, timeout=60)

    content_type = resp.headers.get("content-type", "")
    if "html" in content_type or primary_doc.lower().endswith((".htm", ".html")):
        soup = BeautifulSoup(resp.content, "html.parser")
        # Remove noise tags
        for tag in soup(["script", "style", "ix:header", "ix:hidden", "table"]):
            tag.decompose()
        return soup.get_text(separator="\n", strip=True)
    else:
        return resp.text


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------

def fetch_and_ingest(ticker: str, year: int) -> str:
    """
    Fetch a 10-K filing from SEC EDGAR and index it into ChromaDB.

    Args:
        ticker: Stock ticker symbol (e.g. "AAPL")
        year:   Fiscal year (e.g. 2024)

    Returns:
        Status message string.
    """
    ticker = ticker.upper()
    filename = f"{ticker.lower()}_10k_{year}.edgar"

    collection = _get_collection()

    if _already_indexed(collection, filename):
        return f"{ticker} 10-K {year} is already indexed."

    # Step 1: Resolve CIK
    cik = _ticker_to_cik(ticker)

    # Step 2: Find 10-K filing
    filing = _find_10k_filing(cik, year)

    # Step 3: Download and extract text
    text = _download_text(cik, filing["accession"], filing["primary_doc"])

    if len(text.strip()) < 500:
        raise ValueError(
            "Downloaded document appears to be empty or too short. "
            "The filing may use a format not supported (e.g. XBRL-only)."
        )

    # Step 4: Chunk + infer company name from filing metadata
    company_name = filing.get("entity_name") or ticker
    chunks = _chunk_text(text)

    documents, metadatas, ids = [], [], []
    for idx, chunk in enumerate(chunks):
        cid = _chunk_id(filename, idx // 10 + 1, idx)
        documents.append(chunk)
        metadatas.append({
            "company": company_name,
            "doc_type": "10-K",
            "year": str(year),
            "page": idx // 10 + 1,
            "filename": filename,
        })
        ids.append(cid)

    # Upsert in batches of 100
    batch = 100
    for i in range(0, len(documents), batch):
        collection.upsert(
            documents=documents[i:i + batch],
            metadatas=metadatas[i:i + batch],
            ids=ids[i:i + batch],
        )

    return (
        f"{ticker} 10-K {year} indexed — {len(documents)} chunks stored.\n"
        f"Source: SEC EDGAR, filed {filing['date']}"
    )
