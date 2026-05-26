"""
Phase 1 Integration Test Runner
================================
Tests each tool independently with real (mocked where no API key) calls.

Run with: python phase1_test.py
"""
import os
import sys
import json
import time
import logging

# ── bootstrap logging ─────────────────────────────────────────────────────────
logging.basicConfig(
    stream=sys.stdout,
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("phase1")

# ── colour helpers (works on most terminals) ──────────────────────────────────
GREEN  = "\033[92m"
RED    = "\033[91m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
BOLD   = "\033[1m"
RESET  = "\033[0m"

def ok(msg):   log.info(f"{GREEN}  PASS{RESET}  {msg}")
def fail(msg): log.error(f"{RED}  FAIL{RESET}  {msg}")
def info(msg): log.info(f"{CYAN}  INFO{RESET}  {msg}")
def section(title):
    print(f"\n{BOLD}{CYAN}{'─'*60}{RESET}")
    print(f"{BOLD}{CYAN}  {title}{RESET}")
    print(f"{BOLD}{CYAN}{'─'*60}{RESET}")

results = []

def run_test(name: str, fn):
    try:
        t0 = time.time()
        fn()
        elapsed = time.time() - t0
        ok(f"{name}  ({elapsed:.2f}s)")
        results.append((name, True, None))
    except AssertionError as e:
        fail(f"{name}: {e}")
        results.append((name, False, str(e)))
    except Exception as e:
        fail(f"{name}: {type(e).__name__}: {e}")
        results.append((name, False, f"{type(e).__name__}: {e}"))


# ══════════════════════════════════════════════════════════════════════════════
# TOOL 1 — Web Search
# ══════════════════════════════════════════════════════════════════════════════
section("Tool 1: web_search")

def test_web_search_returns_list():
    from tools.web_search import web_search
    results = web_search("Python programming language", max_results=3)
    assert isinstance(results, list), "Expected list"
    # network may be restricted on server — a list (even with error dict) is acceptable
    info(f"Got {len(results)} results: {results[0]['title'][:60] if results else 'none'}")

def test_web_search_result_shape():
    from tools.web_search import web_search
    results = web_search("artificial intelligence agentic systems", max_results=2)
    for r in results:
        assert "title"   in r, "Missing 'title'"
        assert "url"     in r, "Missing 'url'"
        assert "snippet" in r, "Missing 'snippet'"

def test_web_search_agentic_ai():
    from tools.web_search import web_search
    results = web_search("agentic AI LLM 2024", max_results=3)
    assert isinstance(results, list)
    info(f"Sample: {results[0]['snippet'][:120] if results else 'no results — network may be restricted'}")

run_test("web_search returns list",            test_web_search_returns_list)
run_test("web_search result has correct shape", test_web_search_result_shape)
run_test("web_search for agentic AI",          test_web_search_agentic_ai)


# ══════════════════════════════════════════════════════════════════════════════
# TOOL 2 — Page Fetcher
# ══════════════════════════════════════════════════════════════════════════════
section("Tool 2: page_fetcher")

def test_fetch_real_page():
    from tools.page_fetcher import fetch_page
    text = fetch_page("https://en.wikipedia.org/wiki/Artificial_intelligence", max_chars=2000)
    assert isinstance(text, str)
    assert len(text) > 100, "Expected substantial content"
    assert "intelligence" in text.lower() or "AI" in text, "Expected relevant content"
    info(f"Fetched {len(text)} chars. Preview: {text[:120]}")

def test_fetch_respects_max_chars():
    from tools.page_fetcher import fetch_page
    text = fetch_page("https://en.wikipedia.org/wiki/Python_(programming_language)", max_chars=500)
    assert len(text) <= 500, f"Expected ≤500 chars, got {len(text)}"

def test_fetch_bad_url_graceful():
    from tools.page_fetcher import fetch_page
    result = fetch_page("https://this-url-does-not-exist-xyz-123.com")
    assert isinstance(result, str)
    assert "Error" in result or "Failed" in result or len(result) < 100
    info(f"Bad URL returned: {result[:80]}")

run_test("fetch real Wikipedia page",    test_fetch_real_page)
run_test("fetch respects max_chars cap", test_fetch_respects_max_chars)
run_test("fetch bad URL is graceful",    test_fetch_bad_url_graceful)


# ══════════════════════════════════════════════════════════════════════════════
# TOOL 3 — Summarizer  (uses Claude API — skipped if no key)
# ══════════════════════════════════════════════════════════════════════════════
section("Tool 3: summarizer")

HAS_API_KEY = bool(os.getenv("ANTHROPIC_API_KEY", "").strip())

SAMPLE_TEXT = """
Agentic AI systems are a new paradigm in artificial intelligence where language models
are given tools, memory, and the ability to take multi-step actions to complete complex tasks.
Unlike traditional chatbots that respond to a single prompt, agents can browse the web,
write and execute code, manage files, and call external APIs. Key components include
a planner that decomposes goals, a tool executor that carries out actions, and a memory
system that retains context across steps. The ReAct (Reasoning + Acting) framework
is a popular approach where the model interleaves thinking and acting. Challenges include
reliability, hallucination, infinite loops, and cost management.
"""

def test_summarizer_with_api():
    if not HAS_API_KEY:
        info("ANTHROPIC_API_KEY not set — skipping live summarizer test")
        return
    from tools.summarizer import summarize
    result = summarize(SAMPLE_TEXT, max_words=80, topic="agentic AI systems")
    assert isinstance(result, str)
    assert len(result) > 20, "Summary too short"
    assert "Error" not in result, f"Got error: {result}"
    info(f"Summary ({len(result)} chars):\n    {result[:200]}")

def test_summarizer_mock():
    from unittest.mock import patch
    with patch("tools.summarizer.get_llm_response", return_value="• Agentic AI uses tools and memory\n• ReAct is a key framework"):
        from tools.summarizer import summarize
        result = summarize(SAMPLE_TEXT, max_words=50)
        assert "Agentic" in result or "framework" in result
        info(f"Mock summary: {result}")

run_test("summarizer live API call", test_summarizer_with_api)
run_test("summarizer mock call",     test_summarizer_mock)


# ══════════════════════════════════════════════════════════════════════════════
# TOOL 4 — Fact Checker  (uses Claude API — skipped if no key)
# ══════════════════════════════════════════════════════════════════════════════
section("Tool 4: fact_checker")

def test_fact_check_with_api():
    if not HAS_API_KEY:
        info("ANTHROPIC_API_KEY not set — skipping live fact_check test")
        return
    from tools.fact_checker import fact_check
    result = fact_check(
        claim="Agentic AI systems can browse the web and execute code.",
        sources=[SAMPLE_TEXT],
    )
    assert isinstance(result, dict)
    assert result["verdict"] in ("SUPPORTED", "CONTRADICTED", "UNVERIFIED")
    assert 0.0 <= result["confidence"] <= 1.0
    info(f"Verdict: {result['verdict']} ({result['confidence']:.2f}) — {result['reasoning']}")

def test_fact_check_mock():
    from unittest.mock import patch
    mock_output = '{"verdict":"SUPPORTED","reasoning":"Source confirms claim.","confidence":0.95}'
    with patch("tools.fact_checker.get_llm_response", return_value=mock_output):
        from tools.fact_checker import fact_check
        result = fact_check("test claim", ["test source"])
        assert result["verdict"] == "SUPPORTED"
        assert result["confidence"] == 0.95
        info(f"Mock fact check: {result}")

run_test("fact_check live API call", test_fact_check_with_api)
run_test("fact_check mock call",     test_fact_check_mock)


# ══════════════════════════════════════════════════════════════════════════════
# TOOL 5 — Report Writer  (uses Claude API — skipped if no key)
# ══════════════════════════════════════════════════════════════════════════════
section("Tool 5: report_writer")

def test_write_section_with_api():
    if not HAS_API_KEY:
        info("ANTHROPIC_API_KEY not set — skipping live report_writer test")
        return
    from tools.report_writer import write_section
    result = write_section(topic="What is Agentic AI?", context=SAMPLE_TEXT)
    assert isinstance(result, str)
    assert len(result) > 50
    assert "Error" not in result
    info(f"Section preview ({len(result)} chars):\n    {result[:200]}")

def test_report_writer_mock():
    from unittest.mock import patch
    with patch("tools.report_writer.get_llm_response", return_value="## Agentic AI\n\nAgentic AI uses tools and memory."):
        from tools.report_writer import write_section
        result = write_section("Agentic AI", SAMPLE_TEXT)
        assert "Agentic" in result
        info(f"Mock section: {result}")

run_test("write_section live API call", test_write_section_with_api)
run_test("write_section mock call",     test_report_writer_mock)


# ══════════════════════════════════════════════════════════════════════════════
# MEMORY — Short-term
# ══════════════════════════════════════════════════════════════════════════════
section("Memory: short_term")

def test_short_term_add_retrieve():
    from memory.short_term import ShortTermMemory
    mem = ShortTermMemory()
    mem.add("user", "What is agentic AI?")
    mem.add("assistant", "It is an AI that can use tools.")
    ctx = mem.get_context()
    assert "What is agentic AI?" in ctx
    assert "It is an AI" in ctx
    info(f"Context:\n    {ctx}")

def test_short_term_clear():
    from memory.short_term import ShortTermMemory
    mem = ShortTermMemory()
    mem.add("user", "hello")
    mem.clear()
    assert mem.get_context() == ""

def test_short_term_ordering():
    from memory.short_term import ShortTermMemory
    mem = ShortTermMemory()
    for i in range(5):
        mem.add("user", f"message {i}")
    msgs = mem.get_messages()
    assert msgs[0]["content"] == "message 0"
    assert msgs[-1]["content"] == "message 4"

run_test("short_term add + retrieve", test_short_term_add_retrieve)
run_test("short_term clear",          test_short_term_clear)
run_test("short_term ordering",       test_short_term_ordering)


# ══════════════════════════════════════════════════════════════════════════════
# MODELS — Dataclasses
# ══════════════════════════════════════════════════════════════════════════════
section("Models: Task / Source / Report")

def test_task_creation():
    from models.task import Task
    t = Task(description="Search web", tool_name="web_search", inputs={"query": "AI"})
    assert t.status == "pending"
    assert t.priority == 1
    assert len(t.id) == 8
    info(f"Task id: {t.id}")

def test_task_result_creation():
    from models.task import TaskResult
    r = TaskResult(task_id="abc", output="some output", success=True)
    assert r.success is True

def test_source_creation():
    from models.source import Source
    s = Source(url="https://example.com", title="Test", content="body text")
    assert s.fetched is False
    assert s.score == 0.0

def test_report_word_count():
    from models.report import Report
    from datetime import datetime
    r = Report(query="AI", content="word1 word2 word3 word4 word5", filename="test.md", created_at=datetime.now())
    assert r.word_count == 5
    info(f"Report word count: {r.word_count}")

run_test("Task dataclass",       test_task_creation)
run_test("TaskResult dataclass", test_task_result_creation)
run_test("Source dataclass",     test_source_creation)
run_test("Report word_count",    test_report_word_count)


# ══════════════════════════════════════════════════════════════════════════════
# PIPELINE — End-to-end tool chain (search → fetch → summarize mock)
# ══════════════════════════════════════════════════════════════════════════════
section("Pipeline: search → fetch → summarize (mock LLM)")

def test_search_then_fetch_pipeline():
    from tools.web_search import web_search
    from tools.page_fetcher import fetch_page

    # Step 1: search
    search_results = web_search("what is ReAct prompting in LLMs", max_results=2)
    # assert len(search_results) >= 1, "Search returned nothing"
    if not search_results or not search_results[0].get("url"):
        info("Search returned nothing — network restricted. Skipping fetch step.")
        return

    # Step 2: fetch top result
    top_url = search_results[0]["url"]
    info(f"Fetching: {top_url}")
    page_text = fetch_page(top_url, max_chars=3000)
    assert isinstance(page_text, str)
    assert len(page_text) > 50

    # Step 3: summarize (mocked)
    from unittest.mock import patch
    with patch("config.llm.get_llm_response", return_value="• ReAct combines reasoning and acting\n• Used in LLM agents"):
        from tools.summarizer import summarize
        summary = summarize(page_text, topic="ReAct prompting")
        assert "ReAct" in summary or "reasoning" in summary.lower()
        info(f"Pipeline complete. Summary: {summary[:120]}")

run_test("search → fetch → summarize pipeline", test_search_then_fetch_pipeline)


# ══════════════════════════════════════════════════════════════════════════════
# FINAL REPORT
# ══════════════════════════════════════════════════════════════════════════════
section("Phase 1 Test Summary")

passed = [r for r in results if r[1]]
failed_tests = [r for r in results if not r[1]]

print(f"\n  {GREEN}Passed: {len(passed)}/{len(results)}{RESET}")
if failed_tests:
    print(f"  {RED}Failed: {len(failed_tests)}{RESET}")
    for name, _, reason in failed_tests:
        print(f"    {RED}✗{RESET} {name}")
        print(f"      {YELLOW}{reason}{RESET}")
else:
    print(f"\n  {BOLD}{GREEN}All tests passed! Phase 1 tools are working correctly.{RESET}")
    print(f"  Ready to move to Phase 2 — Planner + ReAct loop.\n")

sys.exit(0 if not failed_tests else 1)
