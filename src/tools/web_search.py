"""Tavily web search tool."""
import os
from tavily import TavilyClient


def web_search(query: str) -> list[dict]:
    """
    Search the web using Tavily API.

    Args:
        query: Search query string.

    Returns:
        List of up to 3 results, each with keys: title, url, content.
    """
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        return [{"title": "Error", "url": "", "content": "TAVILY_API_KEY not set."}]

    client = TavilyClient(api_key=api_key)
    response = client.search(query, max_results=3)

    results = []
    for r in response.get("results", []):
        results.append({
            "title": r.get("title", ""),
            "url": r.get("url", ""),
            "content": r.get("content", ""),
        })
    return results
