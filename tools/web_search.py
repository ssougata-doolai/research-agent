"""
Web search tool — returns a list of search result dicts.

Uses DuckDuckGo by default (free, no API key needed).
Set USE_SERPER=true in .env to use Serper for higher rate limits.
"""
from __future__ import annotations
from typing import List
from config.settings import settings


def web_search(query: str, max_results: int = None) -> List[dict]:
    """
    Search the web for a query.

    Returns:
        List of dicts with keys: title, url, snippet
    """
    n = max_results or settings.MAX_SEARCH_RESULTS
    if settings.USE_SERPER:
        return _serper_search(query, n)
    return _ddg_search(query, n)


def _ddg_search(query: str, max_results: int) -> List[dict]:
    from ddgs import DDGS
    results = []
    with DDGS() as ddgs:
        for r in ddgs.text(query, max_results=max_results):
            results.append({
                "title":   r.get("title", ""),
                "url":     r.get("href",  ""),
                "snippet": r.get("body",  ""),
            })
    return results


def _serper_search(query: str, max_results: int) -> List[dict]:
    import requests
    headers = {"X-API-KEY": settings.SERPER_API_KEY, "Content-Type": "application/json"}
    resp = requests.post(
        "https://google.serper.dev/search",
        headers=headers,
        json={"q": query, "num": max_results},
        timeout=settings.REQUEST_TIMEOUT,
    )
    resp.raise_for_status()
    return [
        {"title": r.get("title", ""), "url": r.get("link", ""), "snippet": r.get("snippet", "")}
        for r in resp.json().get("organic", [])
    ]
