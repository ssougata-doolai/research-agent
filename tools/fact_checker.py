# AFTER
from __future__ import annotations
import json
from config.llm import get_llm_response  


def fact_check(claim: str, sources: list) -> dict:
    sources_text = "\n\n---\n\n".join(str(s) for s in sources[:5])

    prompt = (                                                          
        "You are a fact-checking assistant.\n\n"
        f"Claim to verify:\n{claim}\n\n"
        f"Source texts:\n{sources_text}\n\n"
        'Return ONLY a JSON object with keys: "verdict" (SUPPORTED/CONTRADICTED/UNVERIFIED), '
        '"reasoning" (one sentence), "confidence" (float 0.0-1.0). No markdown.'
    )

    raw = get_llm_response(prompt, max_tokens=512)                    
    try:
        clean = raw.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
        return json.loads(clean)
    except json.JSONDecodeError:
        return {"verdict": "UNVERIFIED", "reasoning": raw, "confidence": 0.0}