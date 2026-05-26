"""
Unit tests for tools/
Run with: pytest tests/test_tools.py -v
"""
import pytest
from unittest.mock import patch, MagicMock


class TestWebSearch:
    def test_ddg_returns_list(self):
        with patch("tools.web_search.DDGS") as mock_ddgs:
            mock_ddgs.return_value.__enter__.return_value.text.return_value = [
                {"title": "T", "href": "https://example.com", "body": "snippet"}
            ]
            from tools.web_search import _ddg_search
            results = _ddg_search("test query", 1)
            assert isinstance(results, list)
            assert results[0]["url"] == "https://example.com"

    def test_empty_results(self):
        with patch("tools.web_search.DDGS") as mock_ddgs:
            mock_ddgs.return_value.__enter__.return_value.text.return_value = []
            from tools.web_search import _ddg_search
            assert _ddg_search("", 5) == []


class TestPageFetcher:
    def test_fetch_extracts_text(self):
        with patch("tools.page_fetcher.requests.get") as mock_get:
            mock_resp = MagicMock()
            mock_resp.text = "<html><body><p>Hello world</p><script>js</script></body></html>"
            mock_resp.raise_for_status = MagicMock()
            mock_get.return_value = mock_resp
            from tools.page_fetcher import fetch_page
            result = fetch_page("https://example.com")
            assert "Hello world" in result
            assert "js" not in result

    def test_fetch_failure_returns_message(self):
        import requests as req
        with patch("tools.page_fetcher.requests.get", side_effect=req.RequestException("timeout")):
            from tools.page_fetcher import fetch_page
            result = fetch_page("https://bad.example.com")
            assert "Failed" in result


class TestFactChecker:
    def test_returns_verdict_dict(self):
        with patch("tools.fact_checker.anthropic.Anthropic") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.messages.create.return_value.content = [
                MagicMock(text='{"verdict":"SUPPORTED","reasoning":"Matches source","confidence":0.9}')
            ]
            from tools.fact_checker import fact_check
            result = fact_check("The sky is blue", ["The sky appears blue."])
            assert result["verdict"] == "SUPPORTED"
            assert 0.0 <= result["confidence"] <= 1.0

    def test_invalid_json_returns_unverified(self):
        with patch("tools.fact_checker.anthropic.Anthropic") as mock_cls:
            mock_client = MagicMock()
            mock_cls.return_value = mock_client
            mock_client.messages.create.return_value.content = [
                MagicMock(text="not json at all")
            ]
            from tools.fact_checker import fact_check
            result = fact_check("some claim", ["some source"])
            assert result["verdict"] == "UNVERIFIED"
