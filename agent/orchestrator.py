"""
Orchestrator — runs the ReAct loop with long-term memory + relevance check.

Changes from Phase 3:
  - After every web_search result, checks if results are relevant
    to the original query using embedding similarity
  - If results are off-topic, warns the planner instead of storing bad data
  - Planner then replans with a different/more specific query
"""
from __future__ import annotations
import logging
from typing import Generator
from .planner import Planner
from .executor import Executor
from memory.short_term import ShortTermMemory
from memory.long_term import LongTermMemory
from models.report import Report

logger = logging.getLogger(__name__)

MAX_STEPS                 = 10
MEMORY_RELEVANCE_THRESHOLD = 0.5   # minimum score to use a memory hit
SEARCH_RELEVANCE_THRESHOLD = 0.3   # minimum score to accept a search result


def _cosine_similarity(v1: list, v2: list) -> float:
    """Dot product of two vectors (both already L2-normalised by MiniLM)."""
    return sum(a * b for a, b in zip(v1, v2))


class Orchestrator:
    def __init__(self):
        self.planner   = Planner()
        self.executor  = Executor()
        self.short_mem = ShortTermMemory()
        self.long_mem  = LongTermMemory()

    def run(self, query: str) -> Generator[dict, None, Report]:
        self.short_mem.clear()
        self.short_mem.add("user", f"Research query: {query}")

        # ── Step 0: check long-term memory first ─────────────────────────────
        yield {"type": "thought", "content": "Checking long-term memory for prior research..."}

        prior_hits = self.long_mem.search(query, top_k=3)
        relevant   = [h for h in prior_hits if h["score"] >= MEMORY_RELEVANCE_THRESHOLD]

        if relevant:
            yield {
                "type": "thought",
                "content": f"Found {len(relevant)} relevant item(s) in memory "
                           f"(scores: {[h['score'] for h in relevant]}). Using cached context."
            }
            for hit in relevant:
                self.short_mem.add("assistant", f"[MEMORY: {hit['key']}] {hit['content']}")
        else:
            yield {"type": "thought", "content": "No relevant memory found. Starting fresh research."}

        yield {"type": "thought", "content": f"Researching: {query}"}

        # embed the original query once — reused for every relevance check
        from memory.embeddings import embed_text
        query_vec = embed_text(query)

        # ── ReAct loop ────────────────────────────────────────────────────────
        for step in range(1, MAX_STEPS + 1):
            yield {"type": "thought", "content": f"Step {step}/{MAX_STEPS} — planning next action..."}

            task = self.planner.plan(self.short_mem.get_context())

            if task is None:
                yield {"type": "thought", "content": "Research complete. Compiling report..."}
                break

            yield {"type": "action", "content": f"Tool: {task.tool_name} | {task.description}"}

            result = self.executor.execute(task)

            preview = result.output[:600] + ("..." if len(result.output) > 600 else "")
            yield {"type": "observation", "content": preview}

            if not result.success:
                self.short_mem.add("assistant", f"[ERROR: {task.tool_name}] {result.output}")
                yield {"type": "thought", "content": "Tool failed — replanning."}
                continue

            # ── relevance check (only for web_search results) ─────────────────
            if task.tool_name == "web_search":
                result_vec = embed_text(result.output[:600])
                score      = _cosine_similarity(query_vec, result_vec)

                yield {
                    "type": "thought",
                    "content": f"Relevance check: score={score:.2f} "
                               f"(threshold={SEARCH_RELEVANCE_THRESHOLD})"
                }

                if score < SEARCH_RELEVANCE_THRESHOLD:
                    # warn the planner — do NOT store this in memory
                    warn_msg = (
                        f"[RELEVANCE WARNING] web_search for "
                        f"'{task.inputs.get('query', '')}' returned off-topic results "
                        f"(similarity={score:.2f}). "
                        f"The results do not appear related to the original query: '{query}'. "
                        f"Please try a more specific or differently worded search query."
                    )
                    self.short_mem.add("assistant", warn_msg)
                    yield {
                        "type": "thought",
                        "content": f"Results appear off-topic (score={score:.2f}). "
                                   f"Asking planner to requery with different terms."
                    }
                    continue   # skip storing in long-term memory, go straight to replanning

            # ── store good results in both memories ───────────────────────────
            self.short_mem.add("assistant", f"[{task.tool_name}] {result.output}")
            self.long_mem.store(
                key=task.description,
                content=result.output,
            )

        else:
            yield {"type": "thought", "content": f"Reached max steps ({MAX_STEPS}). Compiling report..."}

        # ── compile report ─────────────────────────────────────────────────────
        yield {"type": "thought", "content": "Writing final report..."}
        report = self._compile(query)
        yield {"type": "observation", "content": f"Saved: {report.filename} ({report.word_count} words)"}

        return report

    def _compile(self, query: str) -> Report:
        from tools.report_writer import ReportWriter
        return ReportWriter().compile(query, self.short_mem.get_context())