"""
Executor — maps a Task to its tool function and returns a TaskResult.
"""
from __future__ import annotations
import logging
from models.task import Task, TaskResult
from tools.web_search    import web_search
from tools.page_fetcher  import fetch_page
from tools.summarizer    import summarize
from tools.fact_checker  import fact_check
from tools.report_writer import write_section

logger = logging.getLogger(__name__)

TOOL_REGISTRY = {
    "web_search":    web_search,
    "fetch_page":    fetch_page,
    "summarize":     summarize,
    "fact_check":    fact_check,
    "write_section": write_section,
}


class Executor:
    def execute(self, task: Task) -> TaskResult:
        tool_fn = TOOL_REGISTRY.get(task.tool_name)

        if tool_fn is None:
            logger.error("Unknown tool: %s", task.tool_name)
            return TaskResult(
                task_id=task.id,
                output=f"Unknown tool: '{task.tool_name}'. Available: {list(TOOL_REGISTRY)}",
                success=False,
            )
        try:
            logger.info("Executing tool: %s | inputs: %s", task.tool_name, task.inputs)
            output = tool_fn(**task.inputs)
            return TaskResult(task_id=task.id, output=str(output), success=True)
        except TypeError as e:
            logger.error("Bad inputs for %s: %s", task.tool_name, e)
            return TaskResult(task_id=task.id, output=f"Input error: {e}", success=False)
        except Exception as e:
            logger.error("Tool %s raised: %s", task.tool_name, e)
            return TaskResult(task_id=task.id, output=f"Tool error: {e}", success=False)