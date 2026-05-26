"""
Report display — renders the final report with download button.
"""
import streamlit as st
from models.report import Report


def render_report(report: Report) -> None:
    st.divider()
    col1, col2, col3 = st.columns([3, 1, 1])
    with col1:
        st.subheader("Research Report")
        st.caption(f"Query: *{report.query}*")
    with col2:
        st.metric("Words", f"{report.word_count:,}")
    with col3:
        st.download_button(
            label="⬇ Download .md",
            data=report.content,
            file_name=report.filename,
            mime="text/markdown",
            use_container_width=True,
        )
    st.markdown(report.content)