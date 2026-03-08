"""RAG search tool — wraps the retriever for agent use."""
from src.retriever import retrieve


def rag_search(query: str, company: str = None, year: str = None) -> list[dict]:
    """
    Search indexed financial documents.

    Args:
        query:   Natural language search query.
        company: Optional company name filter (e.g. "Apple").
        year:    Optional year filter (e.g. "2024").

    Returns:
        List of up to 5 relevant chunks with metadata and score.
    """
    return retrieve(query, company=company, year=year)
