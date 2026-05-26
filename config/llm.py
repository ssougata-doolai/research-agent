"""
Shared LLM client — wraps Groq so every tool calls one place.

All tools import get_llm_response() instead of instantiating their own client.
To switch models later, change only this file.
"""
from __future__ import annotations
import os
import logging

logger = logging.getLogger(__name__)

MODEL    = os.getenv("MODEL_NAME",  "llama3-70b-8192")
GROQ_KEY = os.getenv("GROQ_API_KEY", "")

_client = None


def _get_client():
    global _client
    if _client is None:
        from groq import Groq
        _client = Groq(api_key=GROQ_KEY)
    return _client


def get_llm_response(prompt: str, max_tokens: int = 1024, system: str = "") -> str:
    """
    Send a prompt to Groq and return the text response.

    Args:
        prompt:     The user message.
        max_tokens: Max tokens in the response.
        system:     Optional system message.

    Returns:
        Response text string.
    """
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    try:
        response = _get_client().chat.completions.create(
            model=MODEL,
            messages=messages,
            max_tokens=max_tokens,
            temperature=0.3,
        )
        text = response.choices[0].message.content.strip()
        logger.debug("LLM response (%d chars)", len(text))
        return text
    except Exception as e:
        logger.error("LLM call failed: %s", e)
        return f"[LLM Error: {e}]"