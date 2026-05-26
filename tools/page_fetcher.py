"""
Page fetcher — downloads a URL and returns clean plain text.

Strips scripts, styles, nav, footer. Truncates to max_chars to
stay within LLM context limits.
"""
from __future__ import annotations
import requests
from bs4 import BeautifulSoup
from config.settings import settings


def fetch_page(url: str, max_chars: int = 8000) -> str:
    """
    Fetch a URL and return cleaned text content.

    Args:
        url:       The page to fetch.
        max_chars: Hard cap on returned text length.

    Returns:
        Plain text string, truncated to max_chars.
    """
    try:
        resp = requests.get(
            url,
            timeout=settings.REQUEST_TIMEOUT,
            headers={"User-Agent": "Mozilla/5.0 (ResearchAgent/1.0)"},
        )
        resp.raise_for_status()
    except requests.RequestException as e:
        return f"Failed to fetch {url}: {e}"

    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form"]):
        tag.decompose()

    lines = [l for l in soup.get_text(separator="\n", strip=True).splitlines() if l.strip()]
    return "\n".join(lines)[:max_chars]
