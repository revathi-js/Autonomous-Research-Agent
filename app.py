"""Streamlit entry point.

Run from the project root (with the backend running):
    streamlit run app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

st.set_page_config(page_title="AI Research Assistant", page_icon=":material/travel_explore:", layout="wide",
                   initial_sidebar_state="expanded")

from frontend import chat_interface, document_library, research_workspace  # noqa: E402
from frontend.api_client import APIError  # noqa: E402
from frontend.components import PAGES, get_client, load_css  # noqa: E402

RENDERERS = {
    "Research": research_workspace.render,
    "Ask": chat_interface.render,
    "My Documents": document_library.render,
}


def sidebar() -> tuple[str, dict]:
    with st.sidebar:
        st.markdown(
            '<div class="ra-brand"><div class="ra-mark"><span></span><span></span><span></span></div><div>'
            '<div class="ra-brand-title">Research Assistant</div>'
            '<div class="ra-brand-sub">Answers you can verify</div></div></div>',
            unsafe_allow_html=True,
        )
        st.divider()
        if st.session_state.get("nav") not in PAGES:
            st.session_state["nav"] = next(iter(PAGES))
        page = st.radio("Navigation", list(PAGES), key="nav", format_func=lambda p: f"{PAGES[p]}  {p}",
                        label_visibility="collapsed")
        # Only show a status note when something is wrong.
        try:
            with st.spinner("Connecting to the research service. This can take up to a minute if it was asleep."):
                health = get_client().health()
            if not health["llm_ready"]:
                st.divider()
                st.markdown('<div class="ra-sidebar-note">AI service not set up. Please contact your administrator.</div>',
                            unsafe_allow_html=True)
        except APIError as exc:
            health = {}
            st.divider()
            st.markdown('<div class="ra-sidebar-note down">Service unavailable. Please make sure the backend is running.</div>',
                        unsafe_allow_html=True)
            # Diagnostic detail for whoever runs the app (the backend address isn't secret; the key is never shown).
            st.caption(f"Tried {get_client().base_url}: {exc.detail}")
    return page, health


def main() -> None:
    load_css()
    page, health = sidebar()
    if not health:
        st.error("The research service is not reachable right now. Please try again in a moment.")
        return
    RENDERERS[page](health)


main()
