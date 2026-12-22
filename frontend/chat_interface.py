"""Ask page: quick questions about your documents, with follow-ups and cited sources."""

from __future__ import annotations

import streamlit as st

from frontend.api_client import APIError
from frontend.components import get_client, page_header, ready_documents, show_error, sources_list

USER_AVATAR = ":material/person:"
ASSISTANT_AVATAR = ":material/neurology:"


def _conversation_picker(client) -> int | None:
    try:
        sessions = client.chat_sessions()
    except APIError as exc:
        show_error(exc)
        sessions = []
    labels: dict[int | None, str] = {None: "New conversation"}
    for s in sessions:
        prefix = "Follow-up on research:" if s["session_type"] == "research" else "Conversation:"
        labels[s["id"]] = f"{prefix} {s['title'][:70]}"
    current = st.session_state.get("chat_session_id")
    if current not in labels:
        labels[current] = "Current conversation"
    keys = list(labels)
    choice = st.selectbox("Conversation", keys, index=keys.index(current), format_func=labels.get)
    if choice != current:
        st.session_state["chat_session_id"] = choice
        st.rerun()
    return choice


def render(health: dict) -> None:
    page_header("Ask", "Quick answers from your documents. Every answer shows its sources, and you can ask follow-ups.",
                eyebrow="Conversational answers")
    client = get_client()
    if not health.get("llm_ready"):
        st.warning("The AI service isn't set up yet, so questions can't be answered. Please contact your administrator.")

    top = st.columns([3, 2, 1], vertical_alignment="bottom")
    with top[0]:
        session_id = _conversation_picker(client)
    documents = ready_documents(client)
    with top[1]:
        selected = st.multiselect("Documents to use", list(documents), placeholder="All my documents")
    with top[2]:
        if st.button("Clear", icon=":material/delete_sweep:", use_container_width=True, disabled=session_id is None,
                     help="Clear this conversation"):
            try:
                client.clear_history(session_id)
                st.rerun()
            except APIError as exc:
                show_error(exc)

    messages: list[dict] = []
    if session_id is not None:
        try:
            messages = client.chat_history(session_id)["messages"]
        except APIError as exc:
            show_error(exc)
            st.session_state["chat_session_id"] = None

    if not messages:
        st.markdown(
            "<div class='ra-empty'><div class='ra-empty-dots'><span></span><span></span><span></span></div>"
            "Try: <i>“Summarise the key points of my documents”</i> or "
            "<i>“What does the report say about costs?”</i></div>",
            unsafe_allow_html=True,
        )
    for m in messages:
        with st.chat_message(m["role"], avatar=USER_AVATAR if m["role"] == "user" else ASSISTANT_AVATAR):
            st.markdown(m["message"])
            if m["role"] == "assistant":
                sources_list(m.get("sources"))

    prompt = st.chat_input("Ask a question about your documents…", disabled=not health.get("llm_ready"))
    if not prompt:
        return
    with st.chat_message("user", avatar=USER_AVATAR):
        st.markdown(prompt)
    with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
        with st.spinner("Looking through your documents…"):
            try:
                reply = client.chat(prompt, session_id, [documents[s] for s in selected] or None)
            except APIError as exc:
                show_error(exc, "Couldn't answer")
                return
    st.session_state["chat_session_id"] = reply["session_id"]
    st.rerun()
