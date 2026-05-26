"""
Integration tests for agent/
Run with: pytest tests/test_agent.py -v
"""
import pytest
from unittest.mock import patch, MagicMock
from models.task import Task


class TestExecutor:
    def test_known_tool_succeeds(self):
        with patch("tools.web_search.DDGS") as mock_ddgs:
            mock_ddgs.return_value.__enter__.return_value.text.return_value = [
                {"title": "T", "href": "http://x.com", "body": "s"}
            ]
            from agent.executor import Executor
            result = Executor().execute(Task(
                description="search", tool_name="web_search",
                inputs={"query": "test", "max_results": 1}
            ))
            assert result.success is True

    def test_unknown_tool_fails_gracefully(self):
        from agent.executor import Executor
        result = Executor().execute(Task(
            description="bad", tool_name="nonexistent", inputs={}
        ))
        assert result.success is False
        assert "Unknown tool" in result.output


class TestShortTermMemory:
    def test_add_and_retrieve(self):
        from memory.short_term import ShortTermMemory
        mem = ShortTermMemory()
        mem.add("user", "What is AI?")
        mem.add("assistant", "AI is artificial intelligence.")
        ctx = mem.get_context()
        assert "What is AI?" in ctx
        assert "AI is artificial intelligence." in ctx

    def test_clear_empties_context(self):
        from memory.short_term import ShortTermMemory
        mem = ShortTermMemory()
        mem.add("user", "test")
        mem.clear()
        assert mem.get_context() == ""
