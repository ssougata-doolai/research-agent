"""
Embeddings — converts text to a float vector using a local model.

Uses sentence-transformers (runs fully locally, no API key needed).
Model is downloaded once (~90MB) and cached by HuggingFace.
"""
from __future__ import annotations
from typing import List

_model = None


def _get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        # small, fast model — good enough for semantic search
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model


def embed_text(text: str) -> List[float]:
    """
    Convert a string to a float vector.

    Args:
        text: Input string (truncated to 512 tokens internally by the model).

    Returns:
        List of floats representing the semantic meaning of the text.
    """
    model = _get_model()
    vector = model.encode(text, show_progress_bar=False)
    return vector.tolist()