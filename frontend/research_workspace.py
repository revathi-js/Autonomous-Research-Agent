"""Research page: ask a question, follow progress, read/download the report, revisit past research."""

from __future__ import annotations

import streamlit as st

from frontend.api_client import APIError
from frontend.components import (
    badge,
    empty_state,
    esc,
    fmt_time,
    get_client,
    navigate,
    page_header,
    ready_documents,
    section_title,
    show_error,
    source_card,
)

FINISHED = {"completed", "failed", "timeout"}

RESEARCH_TYPES = {
    "standard": ("Standard", "A balanced answer to your question."),
    "deep": ("In-depth", "Explores more angles and searches more thoroughly. Takes longer."),
    "comparison": ("Compare documents", "Compares what each selected document says and where they disagree."),
}

# Customer-facing names for the agents' work, in the order they run.
STEPS = [
    ("planner", "Understanding your question"),
    ("retrieval", "Searching your documents"),
    ("web_research", "Searching the web"),
    ("analysis", "Analysing the findings"),
    ("verification", "Fact-checking the claims"),
    ("report", "Writing the report"),
]


# --------------------------------------------------------------------------- #
# New research
# --------------------------------------------------------------------------- #


def _new_research_form(client, web_available: bool, ai_ready: bool) -> None:
    documents = ready_documents(client)
    if not documents:
        st.info("You don't have any documents yet. Upload some first, and the research will be based on them.")
        st.button("Go to My Documents", icon=":material/folder_open:", on_click=navigate, args=("My Documents",))
        return
    if not ai_ready:
        st.warning("The AI service isn't set up yet, so research can't start. Please contact your administrator.")

    with st.form("research_form"):
        question = st.text_area(
            "What would you like to research?", height=100,
            placeholder="e.g. What are the main risks described in these reports, and do they agree?",
        )
        left, right = st.columns(2)
        research_type = left.radio(
            "Research type", list(RESEARCH_TYPES), format_func=lambda k: RESEARCH_TYPES[k][0],
            captions=[v[1] for v in RESEARCH_TYPES.values()],
        )
        selected = right.multiselect("Documents to use", list(documents), placeholder="All my documents")
        use_web = right.toggle("Also search the web", value=False) if web_available else False
        submitted = st.form_submit_button("Start research", type="primary", icon=":material/rocket_launch:",
                                          disabled=not ai_ready)

    if not submitted:
        return
    if len(question.strip()) < 5:
        st.warning("Please type your question (at least 5 characters).")
        return
    if research_type == "comparison" and len(selected or documents) < 2:
        st.warning("To compare documents, you need at least two documents.")
        return
    try:
        session = client.start_research(question.strip(), research_type, [documents[s] for s in selected], use_web)
    except APIError as exc:
        show_error(exc, "Couldn't start the research")
        return
    st.session_state["active_session_id"] = session["id"]
    st.rerun()


# --------------------------------------------------------------------------- #
# Progress
# --------------------------------------------------------------------------- #


def _steps_html(latest: dict[str, str], web_enabled: bool) -> str:
    """Timeline of steps; the dot for each step is drawn and animated in CSS."""
    rows = []
    for agent, label in STEPS:
        if agent == "web_research" and not web_enabled:
            continue
        status = latest.get(agent, "waiting")
        rows.append(f'<div class="ra-step {esc(status)}"><span class="ra-dot"></span>{esc(label)}</div>')
    return f'<div class="ra-steps">{"".join(rows)}</div>'


def _show_progress(client, session: dict) -> None:
    web_enabled = bool((session.get("options") or {}).get("web_enabled"))
    with st.container(key="card-progress"):
        section_title("Working on your research")
        st.caption("This usually takes under a minute. You can leave this page; the research continues in the background.")
        bar = st.progress(0.05)
        steps = st.empty()
        steps.markdown(_steps_html({}, web_enabled), unsafe_allow_html=True)
        latest: dict[str, str] = {}
        try:
            for event, data in client.stream_events(session["id"]):
                if event == "agent" and data["agent_name"] != "supervisor":
                    latest[data["agent_name"]] = data["execution_status"]
                    steps.markdown(_steps_html(latest, web_enabled), unsafe_allow_html=True)
                elif event == "status":
                    bar.progress(max(0.05, float(data.get("progress", 0.0))))
                elif event == "done":
                    bar.progress(1.0)
                    break
        except APIError as exc:
            show_error(exc)
            st.button("Refresh", icon=":material/refresh:")
            return
    st.rerun()


# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #


def _source_html(item: dict) -> str:
    if item.get("source_type") == "web":
        label = f"{item.get('title') or 'Web page'} · {item.get('url')}"
    else:
        parts = [str(item.get("filename"))]
        if item.get("page_number") is not None:
            parts.append(f"page {item['page_number']}")
        if item.get("section"):
            parts.append(f"section “{item['section']}”")
        label = " · ".join(parts)
    text = item.get("text") or ""
    excerpt = text[:900] + ("…" if len(text) > 900 else "")
    return source_card({"evidence_id": item["evidence_id"], "source_type": item.get("source_type"),
                        "label": label, "excerpt": excerpt}, excerpt_chars=901)


def _show_results(client, session: dict) -> None:
    if session["status"] != "completed" or not session.get("report_id"):
        st.error("Sorry, this research couldn't be completed. Please try again, or rephrase your question.")
        if session.get("error_message"):
            with st.expander("Details"):
                st.write(session["error_message"])
        return
    try:
        report = client.get_report(session["report_id"])
    except APIError as exc:
        show_error(exc, "Couldn't load the report")
        return

    actions = st.columns([1, 1, 1.6, 2.4])
    actions[0].download_button(
        "Markdown", report["report_content"].encode("utf-8"), file_name=f"research_{session['id']}.md",
        mime="text/markdown", icon=":material/download:", use_container_width=True,
    )
    pdf_key = f"pdf_{report['id']}"
    if st.session_state.get(pdf_key):
        actions[1].download_button(
            "PDF", st.session_state[pdf_key], file_name=f"research_{session['id']}.pdf",
            mime="application/pdf", icon=":material/download:", use_container_width=True,
        )
    elif actions[1].button("Get PDF", icon=":material/picture_as_pdf:", use_container_width=True):
        try:
            st.session_state[pdf_key] = client.download_report(report["id"], "pdf")
            st.rerun()
        except APIError as exc:
            show_error(exc, "Couldn't create the PDF")
    actions[2].button(
        "Ask follow-up questions", icon=":material/forum:", use_container_width=True, on_click=navigate,
        args=("Ask",), kwargs={"chat_session_id": session["id"]},
    )

    result = session.get("result") or {}
    sources = (result.get("evidence") or []) + (result.get("web_evidence") or [])
    tab_report, tab_sources = st.tabs(["Report", f"Sources ({len(sources)})"])
    with tab_report:
        with st.container(key="card-report"):
            st.markdown(report["report_content"])
    with tab_sources:
        st.caption("The exact passages the research was based on. Citation tags like [D1] in the report point here.")
        st.markdown("".join(_source_html(item) for item in sources), unsafe_allow_html=True)


def _show_session(client, session_id: int) -> None:
    try:
        session = client.get_session(session_id)
    except APIError as exc:
        show_error(exc)
        st.session_state.pop("active_session_id", None)
        return
    head = st.columns([6, 1.3])
    head[0].markdown(
        f"### {esc(session['research_question'])}\n"
        f"{badge(session['status'])} <span class='ra-muted'>{RESEARCH_TYPES.get(session['mode'], ('',))[0]} · "
        f"{fmt_time(session['created_at'])}</span>",
        unsafe_allow_html=True,
    )
    if head[1].button("New research", icon=":material/add:", use_container_width=True):
        st.session_state.pop("active_session_id", None)
        st.rerun()
    if session["status"] in FINISHED:
        _show_results(client, session)
    else:
        _show_progress(client, session)


# --------------------------------------------------------------------------- #
# Past research
# --------------------------------------------------------------------------- #


def _past_research(client) -> None:
    try:
        sessions = client.list_sessions()
    except APIError:
        return
    section_title("Past research")
    if not sessions:
        empty_state("Your completed research will appear here.")
        return
    active = st.session_state.get("active_session_id")
    for s in sessions:
        with st.container(key=f"card-session-{s['id']}"):
            cols = st.columns([7, 1.4, 1, 1], vertical_alignment="center")
            cols[0].markdown(
                f"<span class='ra-item-title'>{esc(s['research_question'][:120])}</span><br>"
                f"<span class='ra-muted'>{fmt_time(s['created_at'])}</span>",
                unsafe_allow_html=True,
            )
            cols[1].markdown(badge(s["status"]), unsafe_allow_html=True)
            if cols[2].button("Open", key=f"open_{s['id']}", disabled=s["id"] == active):
                st.session_state["active_session_id"] = s["id"]
                st.rerun()
            confirm_key = f"confirm_delete_research_{s['id']}"
            if s["status"] not in FINISHED:
                continue
            if st.session_state.get(confirm_key):
                if cols[3].button("Confirm", key=f"yes_{s['id']}", type="primary"):
                    try:
                        client.delete_session(s["id"])
                    except APIError as exc:
                        show_error(exc)
                        return
                    st.session_state.pop(confirm_key, None)
                    if active == s["id"]:
                        st.session_state.pop("active_session_id", None)
                    st.rerun()
            elif cols[3].button("Delete", key=f"del_{s['id']}"):
                st.session_state[confirm_key] = True
                st.rerun()


def render(health: dict) -> None:
    page_header("Research", "Ask a question and get a verified report, with every fact linked to its source.",
                eyebrow="Multi-agent research")
    client = get_client()
    active = st.session_state.get("active_session_id")
    if active:
        _show_session(client, int(active))
    else:
        _new_research_form(client, health.get("web_ready", False), health.get("llm_ready", False))
    st.divider()
    _past_research(client)
