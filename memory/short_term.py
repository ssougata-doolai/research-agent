"""
Short-term memory — in-session conversation buffer.

Holds the Thought/Action/Observation trace for the current run and
passes it as context to the planner at each step.
"""
from __future__ import annotations
from typing import List
from config.settings import settings


class ShortTermMemory:
    def __init__(self, max_tokens: int = None):
        self._max_chars = (max_tokens or settings.SHORT_TERM_MAX_TOKENS) * 4
        self._messages: List[dict] = []

    def add(self, role: str, content: str) -> None:
        """Append a message. role must be 'user' or 'assistant'."""
        self._messages.append({"role": role, "content": content})
        self._trim()

    def get_context(self) -> str:
        """Return the full conversation as a plain string."""
        return "\n".join(f"[{m['role'].upper()}]: {m['content']}" for m in self._messages)

    def get_messages(self) -> List[dict]:
        """Return raw message list for direct API calls."""
        return list(self._messages)

    def clear(self) -> None:
        self._messages = []

    def _trim(self) -> None:
        """Drop oldest messages when context grows too large."""
        while len(self.get_context()) > self._max_chars and len(self._messages) > 2:
            self._messages.pop(0)
