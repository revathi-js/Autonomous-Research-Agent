"""Shared Streamlit UI helpers."""

from __future__ import annotations

import html
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import streamlit as st

from frontend.api_client import APIClient, APIError

# Sidebar order (the first page opens by default) → Material icon shown in the navigation.
PAGES = {
    "My Documents": ":material/folder_open:",
    "Ask": ":material/forum:",
    "Research": ":material/travel_explore:",
}


def esc(value: Any) -> str:
    return html.escape(str(value if value is not None else ""))


def _backend_config() -> tuple[str | None, str]:
    """Backend URL and API key from environment variables, falling back to Streamlit secrets."""
    url, key = os.getenv("API_BASE_URL"), os.getenv("APP_API_KEY")
    if not (url and key):
        try:  # st.secrets raises when no secrets are configured (e.g. local runs)
            url = url or st.secrets.get("API_BASE_URL")
            key = key or st.secrets.get("APP_API_KEY")
        except Exception:  # noqa: BLE001
            pass
    return url or None, key or ""


@st.cache_resource
def _client(base_url: str | None, api_key: str) -> APIClient:
    return APIClient(base_url, api_key)


def get_client() -> APIClient:
    """Client cached per configuration, so updated secrets take effect without a reboot."""
    return _client(*_backend_config())


def load_css() -> None:
    css = (Path(__file__).parent / "styles.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def navigate(page: str, **state: Any) -> None:
    """Button callback: switch page (and set extra session state) on the next run."""
    st.session_state["nav"] = page
    st.session_state.update(state)


def page_header(title: str, subtitle: str = "", eyebrow: str = "") -> None:
    """Animated banner at the top of each page (moving shapes are pure CSS)."""
    eyebrow_html = f'<span class="ra-eyebrow">{esc(eyebrow)}</span>' if eyebrow else ""
    st.markdown(
        '<div class="ra-hero"><div class="ra-hero-shapes"><span class="ring"></span><span class="ring small"></span>'
        '<span class="dot-grid"></span><span class="orb"></span><span class="line"></span></div>'
        f'<div class="ra-hero-content">{eyebrow_html}<p class="ra-hero-title">{esc(title)}</p>'
        f'<p class="ra-hero-sub">{esc(subtitle)}</p></div></div>',
        unsafe_allow_html=True,
    )


def section_title(text: str) -> None:
    st.markdown(f'<div class="ra-section-title">{esc(text)}</div>', unsafe_allow_html=True)


STATUS_LABELS = {
    "completed": "Ready",
    "processing": "Processing",
    "pending": "Queued",
    "running": "In progress",
    "failed": "Failed",
    "timeout": "Timed out",
}


def badge(status: str) -> str:
    return f'<span class="ra-badge {esc(status)}">{esc(STATUS_LABELS.get(status, status))}</span>'


def file_chip(file_type: str) -> str:
    kind = (file_type or "").lower().lstrip(".")
    return f'<span class="ra-chip {esc(kind)}">{esc(kind.upper() or "FILE")}</span>'


def empty_state(message: str) -> None:
    st.markdown(
        '<div class="ra-empty"><div class="ra-empty-dots"><span></span><span></span><span></span></div>'
        f'{esc(message)}</div>',
        unsafe_allow_html=True,
    )


def fmt_time(value: str | None) -> str:
    if not value:
        return ""
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone().strftime("%d %b %Y, %H:%M")
    except ValueError:
        return value


def fmt_size(num: float) -> str:
    for unit in ("B", "KB", "MB"):
        if num < 1024:
            return f"{num:.0f} {unit}" if unit == "B" else f"{num:.1f} {unit}"
        num /= 1024
    return f"{num:.1f} GB"


def show_error(exc: APIError, context: str = "") -> None:
    prefix = f"{context}: " if context else ""
    if exc.status == 503:
        st.warning(f"{prefix}The AI service isn't set up yet. Please contact your administrator.")
    else:
        st.error(f"{prefix}{exc.detail}")


def ready_documents(client: APIClient) -> dict[str, int]:
    """Filename → id for documents that are ready to search."""
    try:
        docs = client.list_documents()
    except APIError:
        return {}
    return {d["filename"]: d["id"] for d in docs if d["processing_status"] == "completed"}


def source_card(source: dict, excerpt_chars: int = 600) -> str:
    """HTML for one cited source (document passages in teal, web pages in amber)."""
    web = source.get("source_type") == "web"
    kind = "Web page" if web else "Document"
    return (
        f'<div class="ra-source{" web" if web else ""}"><div class="ra-source-head">'
        f'<span class="ra-source-id">{esc(source.get("evidence_id", ""))}</span>{kind} · {esc(source.get("label", ""))}</div>'
        f'{esc((source.get("excerpt") or "")[:excerpt_chars])}</div>'
    )


def sources_list(sources: list[dict] | None) -> None:
    """Expandable list of cited sources (used under chat answers)."""
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})", icon=":material/link:"):
        st.markdown("".join(source_card(s, 280) for s in sources), unsafe_allow_html=True)
