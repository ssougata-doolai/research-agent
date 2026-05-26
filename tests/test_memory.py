"""
Tests for memory/
Run with: pytest tests/test_memory.py -v
"""
import pytest
from unittest.mock import patch, MagicMock


class TestShortTermMemory:
    def test_message_ordering(self):
        from memory.short_term import ShortTermMemory
        mem = ShortTermMemory()
        mem.add("user", "first")
        mem.add("assistant", "second")
        msgs = mem.get_messages()
        assert msgs[0]["content"] == "first"
        assert msgs[1]["content"] == "second"

    def test_trim_prevents_overflow(self):
        from memory.short_term import ShortTermMemory
        mem = ShortTermMemory(max_tokens=50)
        for i in range(30):
            mem.add("user", f"message {i} with extra padding text to fill the buffer")
        assert len(mem.get_context()) <= 50 * 4 * 2


class TestEmbeddings:
    def test_openai_provider_called(self):
        with patch("memory.embeddings.settings") as ms:
            ms.EMBEDDING_PROVIDER = "openai"
            ms.OPENAI_API_KEY = "test-key"
            with patch("memory.embeddings._openai_embed", return_value=[0.1, 0.2]) as mock_fn:
                from memory.embeddings import embed_text
                result = embed_text("hello world")
                mock_fn.assert_called_once_with("hello world")
                assert result == [0.1, 0.2]
