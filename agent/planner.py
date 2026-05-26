"""
Planner — asks the LLM what to do next given the current context.

Returns a single Task object, or None when research is complete.
"""
from __future__ import annotations
import json
import logging
from typing import Optional
from models.task import Task
from config.llm import get_llm_response

logger = logging.getLogger(__name__)

PLANNER_PROMPT = """
You are a research planning agent controlling a research assistant.

Your available tools are:
- web_search     inputs: query (str), max_results (int, default 5)
- fetch_page     inputs: url (str), max_chars (int, default 8000)
- summarize      inputs: text (str), max_words (int), topic (str)
- fact_check     inputs: claim (str), sources (list of strings)
- write_section  inputs: topic (str), context (str)

Current research context:
{context}

Decide the single most important next action.
If you have enough information to compile the final report, return {{"done": true}}.

Otherwise return a JSON object with exactly these keys:
  "description"  : short string describing what this step does
  "tool_name"    : one of the tools listed above
  "inputs"       : dict of arguments for that tool
  "priority"     : 1 (high) to 3 (low)

Return ONLY valid JSON. No markdown fences, no explanation.

Examples:
{{"description":"Search for agentic AI overview","tool_name":"web_search","inputs":{{"query":"agentic AI systems overview","max_results":3}},"priority":1}}
{{"done":true}}
"""


class Planner:
    def plan(self, context: str) -> Optional[Task]:
        """
        Given the current research context, return the next Task to run.
        Returns None when the planner decides research is complete.
        """
        prompt = PLANNER_PROMPT.format(context=context[-4000:])  # last 4000 chars keeps it focused
        raw = get_llm_response(prompt, max_tokens=512)

        # strip markdown fences if model adds them
        clean = raw.strip().lstrip("```json").lstrip("```").rstrip("```").strip()

        try:
            data = json.loads(clean)
        except json.JSONDecodeError:
            logger.warning("Planner returned invalid JSON: %s", raw[:200])
            return None

        if data.get("done"):
            logger.info("Planner decided: research complete")
            return None

        try:
            task = Task(
                description=data["description"],
                tool_name=data["tool_name"],
                inputs=data.get("inputs", {}),
                priority=data.get("priority", 1),
            )
            logger.info("Planner next task: [%s] %s", task.tool_name, task.description)
            return task
        except KeyError as e:
            logger.warning("Planner response missing key: %s", e)
            return None