"""
Report writer — two entry points:

  write_section()        — generate one section mid-run (called by executor)
  ReportWriter.compile() — assemble the full final report from all context
"""
from __future__ import annotations
import anthropic
from datetime import datetime
from pathlib import Path
from config.settings import settings
from models.report import Report
from prompts import load_prompt
from config.llm import get_llm_response

def write_section(topic: str, context: str) -> str:
    prompt = (                                          # ✅ prompt inline, no file load
        f"Write a detailed section of a research report.\n\n"
        f"Section topic: {topic}\n\n"
        f"Research context:\n{context[:4000]}\n\n"
        "Use Markdown (## heading, bullet points, **bold** key terms). "
        "Only use facts present in the context. Aim for 200-400 words."
    )
    return get_llm_response(prompt, max_tokens=1024)


class ReportWriter:
    def compile(self, query: str, context: str) -> Report:
        """Compile all gathered context into a full Report and save to outputs/."""
        client = anthropic.Anthropic(api_key=settings.ANTHROPIC_API_KEY)
        prompt = (
            f"You are a research report compiler.\n"
            f"Original query: {query}\n\n"
            f"All research gathered:\n{context[:8000]}\n\n"
            f"Write a complete, well-structured Markdown research report with:\n"
            f"- ## Executive Summary\n"
            f"- ## Key Findings (with inline citations)\n"
            f"- ## Detailed Analysis (2-4 sections)\n"
            f"- ## Conclusion\n"
            f"- ## References\n\n"
            f"Be factual. Only include information present in the gathered research."
        )
        content = get_llm_response(prompt, max_tokens=4096)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"report_{timestamp}.md"
        output_path = Path("outputs") / filename
        output_path.parent.mkdir(exist_ok=True)
        output_path.write_text(content, encoding="utf-8")
        return Report(
            query=query,
            content=content,
            filename=filename,
            created_at=datetime.now(),
        )
