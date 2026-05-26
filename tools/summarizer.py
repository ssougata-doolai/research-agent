"""
Summarizer — condenses long text into key bullet points via LLM.
"""
from __future__ import annotations
from config.settings import settings
from config.llm import get_llm_response
from prompts import load_prompt

_client = None


# def _get_client() -> anthropic.Anthropic:
#     global _client
#     if _client is None:
#         _client = anthropic.Anthropic(api_key=settings.ANTHROPIC_API_KEY)
#     return _client


def summarize(text: str, max_words: int = 200, topic: str = "") -> str:
    """
    Summarize a block of text.

    Args:
        text:      The text to summarize (truncated to 6000 chars internally).
        max_words: Target word count for the summary.
        topic:     Optional focus topic to guide the summary.

    Returns:
        Concise summary string with bullet points.
    """
    # template = load_prompt("summarizer_prompt.txt")
    # prompt = template.format(
    #     text=text[:6000],
    #     max_words=max_words,
    #     topic=topic or "the main topic",
    # )
    # response = _get_client().messages.create(
    #     model=settings.MODEL_NAME,
    #     max_tokens=512,
    #     messages=[{"role": "user", "content": prompt}],
    # )
    # return response.content[0].text.strip()

    focus = topic or "the main topic"
    prompt = (
        f"Summarize the following text in under {max_words} words.\n"
        f"Focus on: {focus}\n\n"
        f"Text:\n{text[:6000]}\n\n"
        "Write a clear, factual summary using bullet points."
    )

    return get_llm_response(prompt, max_words)
