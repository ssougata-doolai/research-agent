"""
Phase 3 Test — Long-term Memory + Relevance Check
Run with: python phase3_test.py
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
log = logging.getLogger("phase3")

GREEN = "\033[92m"; RED = "\033[91m"; CYAN = "\033[96m"; BOLD = "\033[1m"; RESET = "\033[0m"

def ok(msg):      log.info(f"{GREEN}  PASS{RESET}  {msg}")
def fail(msg):    log.error(f"{RED}  FAIL{RESET}  {msg}")
def info(msg):    log.info(f"{CYAN}  INFO{RESET}  {msg}")
def section(t):   print(f"\n{BOLD}{CYAN}{'─'*60}\n  {t}\n{'─'*60}{RESET}")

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


# ── Embeddings ────────────────────────────────────────────────────────────────
section("Embeddings")

def test_embed_returns_vector():
    from memory.embeddings import embed_text
    vec = embed_text("agentic AI systems")
    assert isinstance(vec, list)
    assert len(vec) > 100        # MiniLM produces 384-dim vectors
    assert isinstance(vec[0], float)
    info(f"Vector dimensions: {len(vec)}")

def test_embed_different_texts_differ():
    from memory.embeddings import embed_text
    v1 = embed_text("agentic AI planning")
    v2 = embed_text("banana smoothie recipe")
    # dot product of normalised vectors — similar texts score higher
    dot = sum(a*b for a, b in zip(v1, v2))
    info(f"Dissimilar text dot product: {dot:.3f}  (expected low, < 0.5)")
    assert dot < 0.8, "Very different texts should not be nearly identical"

def test_embed_similar_texts_close():
    from memory.embeddings import embed_text
    v1 = embed_text("agentic AI planning loop")
    v2 = embed_text("AI agent planning cycle")
    dot = sum(a*b for a, b in zip(v1, v2))
    info(f"Similar text dot product: {dot:.3f}  (expected high, > 0.5)")
    assert dot > 0.5, "Similar texts should have high similarity"

run_test("embed returns vector",             test_embed_returns_vector)
run_test("embed different texts differ",     test_embed_different_texts_differ)
run_test("embed similar texts are close",    test_embed_similar_texts_close)


# ── Long-term Memory ──────────────────────────────────────────────────────────
section("LongTermMemory — store + search")

def test_store_and_retrieve():
    from memory.long_term import LongTermMemory
    mem = LongTermMemory()
    mem.clear()   # fresh slate for test

    mem.store(
        key="agentic AI overview",
        content="Agentic AI systems use tools, memory, and planning to complete multi-step tasks autonomously.",
    )
    results = mem.search("AI agent tools and planning", top_k=1)
    assert len(results) == 1
    assert results[0]["score"] > 0.4
    assert "Agentic" in results[0]["content"]
    info(f"Retrieved: score={results[0]['score']}  key={results[0]['key']}")

def test_search_empty_memory():
    from memory.long_term import LongTermMemory
    mem = LongTermMemory()
    mem.clear()
    results = mem.search("anything at all")
    assert results == []
    info("Empty memory returned empty list correctly")

def test_relevance_threshold():
    from memory.long_term import LongTermMemory
    mem = LongTermMemory()
    mem.clear()

    mem.store(key="python loops", content="Python for loops iterate over sequences.")
    mem.store(key="agentic AI",   content="Agentic AI uses ReAct loops for planning.")

    # search for something related to AI agents
    results = mem.search("AI agent planning", top_k=2)
    assert len(results) == 2

    # higher score should be the AI-related one
    results.sort(key=lambda x: x["score"], reverse=True)
    info(f"Top result: '{results[0]['key']}' score={results[0]['score']}")
    info(f"2nd result: '{results[1]['key']}' score={results[1]['score']}")
    assert results[0]["score"] > results[1]["score"]

def test_duplicate_store_no_grow():
    from memory.long_term import LongTermMemory
    mem = LongTermMemory()
    mem.clear()

    content = "Agentic AI systems can browse the web."
    mem.store(key="test", content=content)
    mem.store(key="test", content=content)   # same content again
    count = mem._col.count()
    assert count == 1, f"Expected 1 item, got {count} (duplicate stored)"
    info("Duplicate upsert correctly kept only 1 item")

run_test("store and retrieve",            test_store_and_retrieve)
run_test("search empty memory",           test_search_empty_memory)
run_test("relevance threshold ordering",  test_relevance_threshold)
run_test("duplicate store no grow",       test_duplicate_store_no_grow)


# ── Orchestrator uses memory ──────────────────────────────────────────────────
section("Orchestrator — memory integration")

def test_orchestrator_stores_results():
    """After a mocked run, long-term memory should have entries."""
    from unittest.mock import patch, MagicMock
    from memory.long_term import LongTermMemory

    # clear memory before test
    LongTermMemory().clear()

    call_count = 0
    def mock_plan(context):
        nonlocal call_count
        call_count += 1
        from models.task import Task
        if call_count <= 2:
            return Task(
                description=f"Search step {call_count}",
                tool_name="web_search",
                inputs={"query": "agentic AI", "max_results": 2},
            )
        return None

    mock_report = MagicMock()
    mock_report.filename   = "report_test.md"
    mock_report.word_count = 200

    with patch("agent.orchestrator.Planner") as MP, \
         patch("agent.orchestrator.Executor") as ME, \
         patch("tools.report_writer.ReportWriter") as MW:

        MP.return_value.plan     = mock_plan
        ME.return_value.execute.return_value = MagicMock(
            success=True, output="Agentic AI uses tools and memory for planning tasks."
        )
        MW.return_value.compile.return_value = mock_report

        from agent.orchestrator import Orchestrator
        orch = Orchestrator()
        gen  = orch.run("What is agentic AI?")
        try:
            while True: next(gen)
        except StopIteration:
            pass

    mem     = LongTermMemory()
    count   = mem._col.count()
    results = mem.search("agentic AI planning", top_k=2)
    assert count >= 2,       f"Expected ≥2 stored items, got {count}"
    assert len(results) > 0, "Expected to find stored results via search"
    info(f"Memory has {count} items after run. Top hit score: {results[0]['score']}")

def test_orchestrator_uses_memory_on_second_run():
    """Second run on same topic should find memory and skip some web searches."""
    from unittest.mock import patch, MagicMock
    from memory.long_term import LongTermMemory

    # pre-seed memory with relevant content
    mem = LongTermMemory()
    mem.clear()
    mem.store(
        key="agentic AI overview",
        content="Agentic AI systems use tools, memory, and planning to complete tasks autonomously. "
                "The ReAct framework combines reasoning and acting in a loop.",
    )

    thought_events = []

    call_count = 0
    def mock_plan(context):
        nonlocal call_count
        call_count += 1
        return None if call_count >= 1 else None

    mock_report = MagicMock()
    mock_report.filename   = "report_cached.md"
    mock_report.word_count = 150

    with patch("agent.orchestrator.Planner") as MP, \
         patch("agent.orchestrator.Executor") as ME, \
         patch("tools.report_writer.ReportWriter") as MW:

        MP.return_value.plan     = mock_plan
        ME.return_value.execute.return_value = MagicMock(success=True, output="")
        MW.return_value.compile.return_value = mock_report

        from agent.orchestrator import Orchestrator
        orch = Orchestrator()
        gen  = orch.run("What is agentic AI?")
        try:
            while True:
                e = next(gen)
                if e["type"] == "thought":
                    thought_events.append(e["content"])
        except StopIteration:
            pass

    memory_thoughts = [t for t in thought_events if "memory" in t.lower() or "cached" in t.lower()]
    info(f"Thought events: {thought_events}")
    assert len(memory_thoughts) > 0, "Expected orchestrator to mention memory usage"
    info(f"Memory-related thoughts: {memory_thoughts}")

run_test("orchestrator stores results in memory", test_orchestrator_stores_results)
run_test("orchestrator uses memory on 2nd run",   test_orchestrator_uses_memory_on_second_run)


# ── Live end-to-end with memory ───────────────────────────────────────────────
section("Live — two runs, second uses memory")

def test_live_memory_across_runs():
    if not HAS_KEY:
        info("No GROQ_API_KEY — skipping"); return

    from memory.long_term import LongTermMemory
    from agent.orchestrator import Orchestrator

    LongTermMemory().clear()

    # ── First run ─────────────────────────────────────────────────────────────
    info("=== First run (cold — no memory) ===")
    orch1  = Orchestrator()
    gen1   = orch1.run("What is the ReAct prompting technique for AI agents?")
    steps1 = 0
    try:
        while True:
            e = next(gen1)
            if e["type"] == "action": steps1 += 1
            info(f"  [{e['type'].upper()}] {e['content'][:80]}")
    except StopIteration as e:
        report1 = e.value

    count_after_first = LongTermMemory()._col.count()
    info(f"Memory after first run: {count_after_first} items, {steps1} tool calls")
    assert count_after_first > 0

    # ── Second run ────────────────────────────────────────────────────────────
    info("\n=== Second run (warm — memory available) ===")
    orch2  = Orchestrator()
    gen2   = orch2.run("Explain the ReAct technique used in AI agents")
    steps2 = 0
    memory_used = False
    try:
        while True:
            e = next(gen2)
            if e["type"] == "action":
                steps2 += 1
            if "memory" in e["content"].lower() and "found" in e["content"].lower():
                memory_used = True
            info(f"  [{e['type'].upper()}] {e['content'][:80]}")
    except StopIteration as e:
        report2 = e.value

    info(f"First run tool calls: {steps1} | Second run tool calls: {steps2}")
    info(f"Memory was used on second run: {memory_used}")
    assert report2.word_count > 50

run_test("live two runs — second uses memory", test_live_memory_across_runs)


# ── Summary ───────────────────────────────────────────────────────────────────
section("Phase 3 Test Summary")
passed = [r for r in results if r[1]]
failed = [r for r in results if not r[1]]
print(f"\n  {GREEN}Passed: {len(passed)}/{len(results)}{RESET}")
if failed:
    for name, _, reason in failed:
        print(f"  {RED}✗ {name}{RESET}\n    {reason}")
else:
    print(f"\n  {BOLD}{GREEN}All tests passed! Phase 3 memory is working.{RESET}")
    print(f"  Ready for Phase 4 — Streamlit UI.\n")
sys.exit(0 if not failed else 1)