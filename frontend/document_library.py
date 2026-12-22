"""My Documents page: upload, view and delete documents."""

from __future__ import annotations

import time

import streamlit as st

from frontend.api_client import APIError
from frontend.components import (
    badge,
    empty_state,
    esc,
    file_chip,
    fmt_size,
    fmt_time,
    get_client,
    page_header,
    section_title,
    show_error,
)

FILE_TYPES = ["pdf", "docx", "txt", "md", "markdown"]


def _upload(client) -> None:
    with st.container(key="card-upload"):
        files = st.file_uploader(
            "Add documents (PDF, Word, text or Markdown)", type=FILE_TYPES, accept_multiple_files=True,
            key=f"uploader_{st.session_state.get('uploader_key', 0)}",
        )
        if not st.button("Upload", type="primary", icon=":material/upload:", disabled=not files):
            return
        for file in files:
            try:
                doc, duplicate = client.upload_document(file.name, file.getvalue())
            except APIError as exc:
                show_error(exc, file.name)
                continue
            if duplicate:
                st.info(f"“{file.name}” is already in your documents (as “{doc.get('filename')}”).")
            else:
                st.success(f"“{file.name}” uploaded.")
        st.session_state["uploader_key"] = st.session_state.get("uploader_key", 0) + 1  # reset the picker
        time.sleep(1)
        st.rerun()


def _document_row(client, doc: dict) -> None:
    with st.container(key=f"card-doc-{doc['id']}"):
        cols = st.columns([6, 1.4, 1.2], vertical_alignment="center")
        details = [fmt_size(doc["file_size"])]
        if doc.get("page_count"):
            details.append(f"{doc['page_count']} pages")
        details.append(f"added {fmt_time(doc['upload_date'])}")
        cols[0].markdown(
            f"{file_chip(doc['file_type'])}<span class='ra-item-title'>{esc(doc['filename'])}</span><br>"
            f"<span class='ra-muted'>{esc(' · '.join(details))}</span>",
            unsafe_allow_html=True,
        )
        cols[1].markdown(badge(doc["processing_status"]), unsafe_allow_html=True)
        confirm_key = f"confirm_delete_doc_{doc['id']}"
        busy = doc["processing_status"] in ("pending", "processing")
        if st.session_state.get(confirm_key):
            if cols[2].button("Confirm", key=f"yes_{doc['id']}", type="primary"):
                try:
                    client.delete_document(doc["id"])
                except APIError as exc:
                    show_error(exc)
                    return
                st.session_state.pop(confirm_key, None)
                st.rerun()
        elif cols[2].button("Delete", key=f"del_{doc['id']}", disabled=busy):
            st.session_state[confirm_key] = True
            st.rerun()
        if doc["processing_status"] == "failed":
            st.error(f"This document couldn't be read: {doc.get('error_message') or 'unknown error'}")


def render(health: dict) -> None:
    page_header("My Documents", "The documents your research and answers are based on.", eyebrow="Document library")
    client = get_client()
    _upload(client)

    section_title("Your documents")
    search = st.text_input("Find a document", placeholder="Search by name…", label_visibility="collapsed",
                           icon=":material/search:")
    try:
        docs = client.list_documents(search or None)
    except APIError as exc:
        show_error(exc)
        return
    if not docs:
        empty_state("No documents found." if search else "No documents yet. Add PDF, Word, text or Markdown files above.")
        return
    for doc in docs:
        _document_row(client, doc)

    if any(d["processing_status"] in ("pending", "processing") for d in docs):
        st.caption("Preparing new documents. This page refreshes automatically.")
        time.sleep(2)
        st.rerun()
