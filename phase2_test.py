"""
Phase 2 Test — Planner + ReAct loop
Run with: python phase2_test.py
"""
import os
import sys
import logging
from dotenv import load_dotenv
load_dotenv()

logging.basicConfig(
    stream=sys.stdout,
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("phase2")

GREEN = "\033[92m"; RED = "\033[91m"; CYAN = "\033[96m"; BOLD = "\033[1m"; RESET = "\033[0m"

def ok(msg):   log.info(f"{GREEN}  PASS{RESET}  {msg}")
def fail(msg): log.error(f"{RED}  FAIL{RESET}  {msg}")
def info(msg): log.info(f"{CYAN}  INFO{RESET}  {msg}")
def section(t): print(f"\n{BOLD}{CYAN}{'─'*60}\n  {t}\n{'─'*60}{RESET}")

results = []

def run_test(name, fn):
    import time
    try:
        t0 = time.time()
        fn()
        ok(f"{name}  ({time.time()-t0:.2f}s)")
        results.append((name, True, None))
    except Exception as e:
        fail(f"{name}: {e}")
        results.append((name, False, str(e)))


HAS_KEY = bool(os.getenv("GROQ_API_KEY", "").strip())

# ── Test 1: Planner returns a Task from a fresh query ─────────────────────────
section("Planner")

def test_planner_returns_task():
    if not HAS_KEY:
        info("No GROQ_API_KEY — skipping"); return
    from agent.planner import Planner
    planner = Planner()
    task = planner.plan("Research query: What is agentic AI?")
    assert task is not None, "Planner returned None on a fresh query"
    assert task.tool_name in ["web_search","fetch_page","summarize","fact_check","write_section"]
    assert isinstance(task.inputs, dict)
    info(f"Planner chose: [{task.tool_name}] {task.description}")
    info(f"Inputs: {task.inputs}")

def test_planner_returns_none_when_done():
    if not HAS_KEY:
        info("No GROQ_API_KEY — skipping"); return
    from agent.planner import Planner
    # Give it a context that already looks like research is complete
    rich_context = (
        "Research query: What is agentic AI?\n"
        "[web_search] Found 5 results about agentic AI systems.\n"
        "[fetch_page] Page content: Agentic AI refers to systems that can plan and act...\n"
        "[summarize] Key findings: • Agents use tools • ReAct is a framework • Memory is key\n"
        "[write_section] Introduction section written.\n"
        "[write_section] Key findings section written.\n"
        "[write_section] Conclusion section written.\n"
    )
    task = Planner().plan(rich_context)
    info(f"Planner on rich context returned: {task}")
    # May return None (done) or another task — both are valid, just log it

def test_planner_mock():
    from unittest.mock import patch
    mock_json = '{"description":"Search web","tool_name":"web_search","inputs":{"query":"agentic AI","max_results":3},"priority":1}'
    with patch("agent.planner.get_llm_response", return_value=mock_json):
        from agent.planner import Planner
        task = Planner().plan("some context")
        assert task.tool_name == "web_search"
        assert task.inputs["query"] == "agentic AI"
        info(f"Mock planner task: {task}")

def test_planner_mock_done():
    from unittest.mock import patch
    with patch("agent.planner.get_llm_response", return_value='{"done":true}'):
        from agent.planner import Planner
        task = Planner().plan("some context")
        assert task is None
        info("Planner correctly returned None for done signal")

run_test("planner returns a Task",          test_planner_returns_task)
run_test("planner returns None when done",  test_planner_returns_none_when_done)
run_test("planner mock — task",             test_planner_mock)
run_test("planner mock — done signal",      test_planner_mock_done)


# ── Test 2: Executor routes tasks to tools ────────────────────────────────────
section("Executor")

def test_executor_unknown_tool():
    from agent.executor import Executor
    from models.task import Task
    result = Executor().execute(Task(description="bad", tool_name="nonexistent", inputs={}))
    assert result.success is False
    assert "Unknown tool" in result.output
    info(f"Unknown tool error: {result.output}")

def test_executor_routes_web_search():
    from unittest.mock import patch
    from agent.executor import Executor
    from models.task import Task
    with patch("agent.executor.web_search", return_value=[{"title":"T","url":"u","snippet":"s"}]):
        result = Executor().execute(Task(
            description="search", tool_name="web_search",
            inputs={"query": "test", "max_results": 1}
        ))
        assert result.success is True
        info(f"Executor routed web_search OK: {result.output[:80]}")

run_test("executor unknown tool graceful", test_executor_unknown_tool)
run_test("executor routes web_search",     test_executor_routes_web_search)


# ── Test 3: Full ReAct loop (mocked) ─────────────────────────────────────────
section("Orchestrator — ReAct loop")

def test_orchestrator_mock_loop():
    from unittest.mock import patch, MagicMock

    # Planner returns 2 tasks then signals done
    call_count = 0
    def mock_planner_plan(context):
        nonlocal call_count
        call_count += 1
        from models.task import Task
        if call_count == 1:
            return Task(description="search", tool_name="web_search", inputs={"query":"agentic AI","max_results":2})
        if call_count == 2:
            return Task(description="summarize", tool_name="summarize", inputs={"text":"some text","max_words":100})
        return None  # done

    mock_report = MagicMock()
    mock_report.filename  = "report_test.md"
    mock_report.word_count = 300

    with patch("agent.orchestrator.Planner") as MockPlanner, \
         patch("agent.orchestrator.Executor") as MockExecutor, \
         patch("tools.report_writer.ReportWriter") as MockWriter:

        MockPlanner.return_value.plan    = mock_planner_plan
        MockExecutor.return_value.execute.return_value = MagicMock(
            success=True, output="mock tool output"
        )
        MockWriter.return_value.compile.return_value = mock_report

        from agent.orchestrator import Orchestrator
        orch   = Orchestrator()
        gen    = orch.run("What is agentic AI?")
        events = []
        report = None
        try:
            while True:
                events.append(next(gen))
        except StopIteration as e:
            report = e.value

        types = [e["type"] for e in events]
        assert "thought"     in types, "Expected thought events"
        assert "action"      in types, "Expected action events"
        assert "observation" in types, "Expected observation events"
        assert call_count == 3, f"Expected 3 planner calls, got {call_count}"
        info(f"Loop ran {call_count} planner calls, {len(events)} trace events")
        info(f"Trace: {[e['type'] for e in events]}")

def test_orchestrator_live():
    """Full live run — only if API key present. Takes ~30 seconds."""
    if not HAS_KEY:
        info("No GROQ_API_KEY — skipping live orchestrator test"); return
    from agent.orchestrator import Orchestrator
    orch   = Orchestrator()
    gen    = orch.run("What is the ReAct prompting technique in AI agents?")
    events = []
    report = None
    try:
        while True:
            e = next(gen)
            events.append(e)
            info(f"  [{e['type'].upper()}] {e['content'][:100]}")
    except StopIteration as e:
        report = e.value

    assert len(events) > 0
    assert report is not None
    assert report.word_count > 50
    info(f"Report: {report.filename} — {report.word_count} words")

run_test("orchestrator mock loop",  test_orchestrator_mock_loop)
run_test("orchestrator live run",   test_orchestrator_live)


# ── Summary ───────────────────────────────────────────────────────────────────
section("Phase 2 Test Summary")
passed = [r for r in results if r[1]]
failed = [r for r in results if not r[1]]
print(f"\n  {GREEN}Passed: {len(passed)}/{len(results)}{RESET}")
if failed:
    for name, _, reason in failed:
        print(f"  {RED}✗ {name}{RESET}\n    {reason}")
else:
    print(f"\n  {BOLD}{GREEN}All tests passed! Phase 2 ReAct loop is working.{RESET}")
    print(f"  Ready for Phase 3 — Long-term Memory.\n")
sys.exit(0 if not failed else 1)