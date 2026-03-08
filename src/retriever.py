"""ChromaDB vector search and retrieval."""
import logging
import os
import chromadb
from chromadb.utils import embedding_functions

logger = logging.getLogger(__name__)


def _get_collection():
    db_path = os.getenv("CHROMA_DB_PATH", "./data/chroma")
    model_name = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    client = chromadb.PersistentClient(path=db_path)
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=model_name)
    return client.get_or_create_collection("financial_docs", embedding_function=ef)


def retrieve(
    query: str,
    company: str = None,
    year: str = None,
    top_k: int = None,
    score_threshold: float = None,
) -> list[dict]:
    """
    Search ChromaDB for chunks relevant to query.

    Returns list of dicts with keys: text, company, doc_type, year, page, filename, score.
    """
    top_k = top_k if top_k is not None else int(os.getenv("TOP_K_RESULTS", 5))
    score_threshold = score_threshold if score_threshold is not None else float(os.getenv("SCORE_THRESHOLD", 0.3))

    collection = _get_collection()

    where = {}
    if company and year:
        where = {"$and": [{"company": company}, {"year": year}]}
    elif company:
        where = {"company": company}
    elif year:
        where = {"year": year}

    kwargs = {"query_texts": [query], "n_results": top_k, "include": ["documents", "metadatas", "distances"]}
    if where:
        kwargs["where"] = where

    try:
        results = collection.query(**kwargs)
    except Exception as e:
        logger.warning("ChromaDB query failed (where=%s): %s", kwargs.get("where"), e)
        return []

    chunks = []
    docs = results["documents"][0]
    metas = results["metadatas"][0]
    distances = results["distances"][0]

    for doc, meta, dist in zip(docs, metas, distances):
        # ChromaDB returns L2 distance; convert to a 0-1 similarity score
        score = 1 / (1 + dist)
        if score < score_threshold:
            continue
        chunks.append({
            "text": doc,
            "company": meta.get("company", ""),
            "doc_type": meta.get("doc_type", ""),
            "year": meta.get("year", ""),
            "page": meta.get("page", 0),
            "filename": meta.get("filename", ""),
            "score": round(score, 4),
        })

    return chunks


def list_companies() -> list[str]:
    """Return all unique company names in the vector store."""
    collection = _get_collection()
    result = collection.get(include=["metadatas"])
    companies = {m.get("company", "") for m in result["metadatas"] if m.get("company")}
    return sorted(companies)
