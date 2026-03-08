"""
PDF ingestion pipeline.

Usage:
    python3 src/ingest.py --folder ./docs/reports
"""
import argparse
import hashlib
import os
import re

import pdfplumber
import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv

load_dotenv()

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 500))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 50))
DB_PATH = os.getenv("CHROMA_DB_PATH", "./data/chroma")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_collection():
    client = chromadb.PersistentClient(path=DB_PATH)
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=EMBEDDING_MODEL)
    return client.get_or_create_collection("financial_docs", embedding_function=ef)


def _already_indexed(collection, filename: str) -> bool:
    result = collection.get(where={"filename": filename}, limit=1)
    return len(result["ids"]) > 0


def _chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping token-approximate chunks (splitting on words)."""
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        if chunk.strip():
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def _infer_metadata(filename: str) -> dict:
    """
    Attempt to extract company, doc_type, and year from the filename.
    Expected pattern: company_doctype_year.pdf  e.g. apple_10k_2024.pdf
    Falls back to empty strings when pattern doesn't match.
    """
    base = os.path.splitext(filename)[0].lower()
    parts = base.split("_")

    company = parts[0] if len(parts) >= 1 else ""
    year = ""
    doc_type = ""

    for part in parts[1:]:
        if re.fullmatch(r"\d{4}", part):
            year = part
        elif part in ("10k", "10-k", "earnings", "annual", "report"):
            doc_type = part.replace("10k", "10-K")

    return {"company": company.capitalize(), "doc_type": doc_type or "report", "year": year}


def _chunk_id(filename: str, page: int, chunk_idx: int) -> str:
    raw = f"{filename}::p{page}::c{chunk_idx}"
    return hashlib.md5(raw.encode()).hexdigest()


# ---------------------------------------------------------------------------
# Core ingestion
# ---------------------------------------------------------------------------

def ingest_pdf(filepath: str, collection) -> int:
    """Parse a single PDF, chunk it, and store in ChromaDB. Returns chunk count."""
    filename = os.path.basename(filepath)
    meta_base = _infer_metadata(filename)

    documents, metadatas, ids = [], [], []

    with pdfplumber.open(filepath) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            if not text.strip():
                continue

            chunks = _chunk_text(text)
            for idx, chunk in enumerate(chunks):
                chunk_id = _chunk_id(filename, page_num, idx)
                documents.append(chunk)
                metadatas.append({
                    **meta_base,
                    "page": page_num,
                    "filename": filename,
                })
                ids.append(chunk_id)

    if documents:
        # Upsert in batches of 100 to avoid memory pressure
        batch = 100
        for i in range(0, len(documents), batch):
            collection.upsert(
                documents=documents[i:i+batch],
                metadatas=metadatas[i:i+batch],
                ids=ids[i:i+batch],
            )

    return len(documents)


def ingest_folder(folder: str):
    os.makedirs(DB_PATH, exist_ok=True)
    collection = _get_collection()

    pdf_files = [f for f in os.listdir(folder) if f.lower().endswith(".pdf")]
    if not pdf_files:
        print(f"No PDF files found in {folder}")
        return

    for filename in sorted(pdf_files):
        filepath = os.path.join(folder, filename)

        if _already_indexed(collection, filename):
            print(f"  [skip] {filename} — already indexed")
            continue

        print(f"  [indexing] {filename} ...", end=" ", flush=True)
        try:
            count = ingest_pdf(filepath, collection)
            print(f"{count} chunks stored")
        except Exception as e:
            print(f"ERROR: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest PDFs into ChromaDB")
    parser.add_argument("--folder", default="./docs/reports", help="Folder with PDF files")
    args = parser.parse_args()
    ingest_folder(args.folder)
