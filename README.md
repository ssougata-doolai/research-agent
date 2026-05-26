# Research Assistant Agent

An agentic AI system that autonomously researches any topic by searching the web, reading pages, summarizing findings, fact-checking claims, and compiling a structured report — all without manual intervention.

Built with **Groq (Llama 3)**, **ChromaDB**, and a **ReAct loop** (Reasoning + Acting).

---

## What it does

You give it a question. It figures out the rest.

```
You:   "What is the ReAct prompting technique in AI agents?"

Agent: Checking long-term memory...
       No relevant memory found. Starting fresh research.
       Step 1 — web_search: "ReAct prompting technique AI agents"
       Relevance check: score=0.72 ✓
       Step 2 — fetch_page: top result URL
       Step 3 — summarize: compress page content
       Step 4 — write_section: draft findings
       Step 5 — Planner says done. Compiling report...
       Report saved: report_20260524_230721.md (620 words)
```

Second time you ask about the same topic — it finds it in memory and skips the web search entirely.

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                     Streamlit UI                        │
│         query input · live trace · report display       │
└────────────────────────┬────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────┐
│                    Orchestrator                         │
│              ReAct loop · memory check                  │
└──────────┬─────────────────────────────┬────────────────┘
           │                             │
┌──────────▼──────────┐     ┌────────────▼───────────────┐
│       Planner        │     │         Executor           │
│  LLM decides next   │     │  routes Task to tool       │
│  tool to call       │     │                            │
└─────────────────────┘     └──┬─────────────────────────┘
                               │
              ┌────────────────┼────────────────────┐
              │                │                    │
    ┌─────────▼──────┐ ┌───────▼───────┐ ┌─────────▼──────┐
    │   web_search   │ │  page_fetcher │ │   summarizer   │
    │   fact_check   │ │ report_writer │ │                │
    └────────────────┘ └───────────────┘ └────────────────┘
                               │
              ┌────────────────┼────────────────────┐
              │                                     │
   ┌──────────▼────────┐             ┌──────────────▼──────┐
   │  Short-term memory│             │  Long-term memory   │
   │  (in-session RAM) │             │  (ChromaDB on disk) │
   └───────────────────┘             └─────────────────────┘
```

---

## Project structure

```
research_agent/
│
├── main.py                   # Entry point → streamlit run main.py
├── .env                      # Your API keys (never committed)
├── .env.example              # Template showing required variables
├── requirements.txt
│
├── agent/
│   ├── orchestrator.py       # ReAct loop + memory + relevance check
│   ├── planner.py            # LLM decides next action
│   └── executor.py           # Routes tasks to tools
│
├── tools/
│   ├── web_search.py         # DuckDuckGo / Serper search
│   ├── page_fetcher.py       # URL → clean text
│   ├── summarizer.py         # LLM text compression
│   ├── fact_checker.py       # Claim verification
│   └── report_writer.py      # Section + full report writer
│
├── memory/
│   ├── short_term.py         # In-session conversation buffer
│   ├── long_term.py          # ChromaDB persistent vector store
│   └── embeddings.py         # Local sentence-transformers embeddings
│
├── models/
│   ├── task.py               # Task + TaskResult dataclasses
│   ├── source.py             # Source dataclass
│   └── report.py             # Report dataclass
│
├── config/
│   ├── llm.py                # Shared Groq client
│   ├── settings.py           # All env vars in one place
│   └── logging_config.py     # Structured logging
│
├── ui/
│   ├── app.py                # Streamlit layout
│   └── components/
│       ├── query_input.py    # Search bar
│       ├── trace_viewer.py   # Live trace stream
│       └── report_display.py # Report + download button
│
├── outputs/                  # Generated reports saved here
├── phase1_test.py            # Tool layer tests
├── phase2_test.py            # ReAct loop tests
└── phase3_test.py            # Memory tests
```

---

## Setup

**1. Clone the repo**
```bash
git clone https://github.com/ssougata-doolai/research-agent.git
cd research-agent
```

**2. Create virtual environment**
```bash
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Configure environment**
```bash
cp .env.example .env
# open .env and add your GROQ_API_KEY
```

Get a free Groq API key at: https://console.groq.com

**5. Run**
```bash
streamlit run main.py
```

Open http://localhost:8501 in your browser.

---

## Run tests

```bash
python phase1_test.py   # tool layer — 20 tests
python phase2_test.py   # ReAct loop — 8 tests
python phase3_test.py   # memory    — 10 tests
```

---

## Tech stack

| Component | Technology |
|---|---|
| LLM | Llama 3.3 70B via Groq (free) |
| Agent framework | Custom ReAct loop |
| Web search | DuckDuckGo (ddgs) |
| Embeddings | all-MiniLM-L6-v2 (local, free) |
| Vector memory | ChromaDB |
| Frontend | Streamlit |
| Language | Python 3.10+ |

---

## Key concepts demonstrated

**ReAct loop** — the agent alternates between reasoning (deciding what to do) and acting (calling a tool), repeating until it has enough to write a report.

**Two-layer memory** — short-term memory holds the current session context; long-term memory persists research across sessions using vector similarity search.

**Relevance checking** — after every web search, the results are compared against the original query using embedding similarity. Off-topic results trigger a replan instead of polluting memory.

**Tool isolation** — every tool is independently testable with no knowledge of the agent. Adding a new tool means one new file and one line in the executor registry.

---

## Roadmap

- [ ] Add Serper search for better results
- [ ] PDF export for reports
- [ ] Multi-query parallel search
- [ ] Source credibility scoring
- [ ] Slack / email delivery of reports

---

## License

MIT