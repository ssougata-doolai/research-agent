"""
Centralised settings loaded from environment variables via .env

All constants live here. Never hardcode keys or limits elsewhere.
"""
from __future__ import annotations
import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    # API keys
    GROQ_API_KEY:      str = os.getenv("GROQ_API_KEY",      "")
    ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")
    OPENAI_API_KEY:    str = os.getenv("OPENAI_API_KEY",    "")
    SERPER_API_KEY:    str = os.getenv("SERPER_API_KEY",    "")

    # LLM
    MODEL_NAME: str = os.getenv("MODEL_NAME", "claude-sonnet-4-20250514")

    # Memory
    CHROMA_DB_PATH:        str = os.getenv("CHROMA_DB_PATH",        "./chroma_store")
    SHORT_TERM_MAX_TOKENS: int = int(os.getenv("SHORT_TERM_MAX_TOKENS", "8000"))
    EMBEDDING_PROVIDER:    str = os.getenv("EMBEDDING_PROVIDER",    "openai")

    # Tools
    USE_SERPER:         bool = os.getenv("USE_SERPER",         "false").lower() == "true"
    REQUEST_TIMEOUT:    int  = int(os.getenv("REQUEST_TIMEOUT",    "10"))
    MAX_SEARCH_RESULTS: int  = int(os.getenv("MAX_SEARCH_RESULTS", "5"))

    # Agent loop
    MAX_STEPS: int = int(os.getenv("MAX_STEPS", "10"))


settings = Settings()
