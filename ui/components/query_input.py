"""Search bar + submit button. Returns the query string or empty string."""
import streamlit as st


def render_query_input() -> str:
    with st.form("query_form", clear_on_submit=False):
        col1, col2 = st.columns([5, 1])
        with col1:
            query = st.text_input(
                "query",
                placeholder="e.g. What are the latest advances in agentic AI systems?",
                label_visibility="collapsed",
            )
        with col2:
            submitted = st.form_submit_button("Research", use_container_width=True)
    return query.strip() if submitted and query.strip() else ""
