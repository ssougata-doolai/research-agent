"""
Streamlit app — main UI layout.

Run with: streamlit run main.py
"""
import streamlit as st
from dotenv import load_dotenv
load_dotenv()


def run_app():
    st.set_page_config(
        page_title="Research Assistant Agent",
        page_icon="🔍",
        layout="wide",
    )

    # ── header ────────────────────────────────────────────────────────────────
    st.title("🔍 Research Assistant Agent")
    st.caption("Powered by Groq · Llama 3 · Agentic ReAct loop · ChromaDB memory")
    st.divider()

    # ── sidebar ───────────────────────────────────────────────────────────────
    with st.sidebar:
        st.header("⚙️ Settings")

        show_trace = st.toggle("Show reasoning trace", value=True)

        st.divider()
        st.subheader("🧠 Long-term Memory")

        # show how many items are in memory
        try:
            from memory.long_term import LongTermMemory
            mem   = LongTermMemory()
            count = mem._col.count()
            st.info(f"{count} item(s) stored")
            if st.button("🗑️ Clear memory", use_container_width=True):
                mem.clear()
                st.success("Memory cleared.")
                st.rerun()
        except Exception as e:
            st.warning(f"Memory unavailable: {e}")

        st.divider()
        st.caption("Reports are saved to `outputs/`")
        st.caption("Built with LangChain · Groq · ChromaDB")

    # ── query input ───────────────────────────────────────────────────────────
    from ui.components.query_input import render_query_input
    query = render_query_input()

    # ── run agent ─────────────────────────────────────────────────────────────
    if query:
        from agent.orchestrator import Orchestrator
        from ui.components.trace_viewer   import render_trace
        from ui.components.report_display import render_report

        trace_placeholder  = st.empty()
        report_placeholder = st.empty()

        trace_log = []
        report    = None

        status = st.status("🤖 Agent is thinking...", expanded=True)

        with status:
            gen = Orchestrator().run(query)
            try:
                while True:
                    event = next(gen)
                    trace_log.append(event)

                    # stream trace live inside the status box
                    etype   = event.get("type", "")
                    content = event.get("content", "")
                    if etype == "thought":
                        st.write(f"💭 {content}")
                    elif etype == "action":
                        st.write(f"⚡ {content}")
                    elif etype == "observation":
                        st.write(f"👁️ {content[:120]}...")

            except StopIteration as e:
                report = e.value

            status.update(label="✅ Research complete!", state="complete")

        # ── show full trace ───────────────────────────────────────────────────
        if show_trace:
            with trace_placeholder.container():
                render_trace(trace_log)

        # ── show report ───────────────────────────────────────────────────────
        if report:
            with report_placeholder.container():
                render_report(report)