"""
Trace viewer — renders the live Thought / Action / Observation stream.
"""
import streamlit as st

STYLE = {
    "thought":     ("💭", "blue"),
    "action":      ("⚡", "orange"),
    "observation": ("👁️", "green"),
}


def render_trace(trace_log: list) -> None:
    st.subheader("Agent Reasoning Trace")
    for event in trace_log:
        etype   = event.get("type", "thought")
        content = event.get("content", "")
        icon, color = STYLE.get(etype, ("•", "gray"))
        with st.expander(f"{icon}  {etype.capitalize()}", expanded=True):
            st.markdown(f":{color}[{content}]")