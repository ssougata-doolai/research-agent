# quick_test.py  — drop this in your project root and run it
from dotenv import load_dotenv
load_dotenv()

from agent.orchestrator import Orchestrator

orch = Orchestrator()
gen  = orch.run("What is the ReAct prompting technique in AI agents?")

try:
    while True:
        e = next(gen)
        print(f"[{e['type'].upper():12}] {e['content'][:100]}")
except StopIteration as e:
    report = e.value
    print(f"\nReport saved: {report.filename} ({report.word_count} words)")