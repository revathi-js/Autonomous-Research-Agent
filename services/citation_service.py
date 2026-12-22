"""Evidence bookkeeping and citation validation.

Every piece of retrieved information becomes an *evidence item* with a stable ID
(``D1``, ``D2`` … for uploaded documents, ``W1`` … for web pages). LLMs may only
cite these IDs. After generation, citations are validated deterministically:
unknown IDs are removed and reported, and the reference list is built from the
evidence store — never from model output — so references cannot be fabricated.
"""

from __future__ import annotations

import re
from typing import Any

from backend.core.security import detect_injection, wrap_untrusted
from rag.vector_store import RetrievedChunk
from utils.helpers import truncate

CITATION_PATTERN = re.compile(r"\[((?:[DW]\d+)(?:\s*,\s*[DW]\d+)*)\]")
_SINGLE_ID = re.compile(r"[DW]\d+")


def evidence_from_chunk(chunk: RetrievedChunk, evidence_id: str, query: str = "") -> dict[str, Any]:
    return {
        "evidence_id": evidence_id,
        "source_type": "document",
        "text": chunk.text,
        "document_id": chunk.document_id,
        "filename": chunk.filename,
        "page_number": chunk.page_number,
        "section": chunk.section,
        "chunk_id": chunk.chunk_id,
        "url": None,
        "title": chunk.filename,
        "score": chunk.rerank_score if chunk.rerank_score is not None else chunk.semantic_score,
        "semantic_score": chunk.semantic_score,
        "keyword_score": chunk.keyword_score,
        "retrieval_method": chunk.retrieval_method,
        "query": query,
        "suspected_injection": detect_injection(chunk.text),
    }


def evidence_from_web(result: dict[str, Any], evidence_id: str, query: str = "") -> dict[str, Any]:
    text = result.get("content") or result.get("snippet") or ""
    return {
        "evidence_id": evidence_id,
        "source_type": "web",
        "text": text,
        "document_id": None,
        "filename": None,
        "page_number": None,
        "section": None,
        "chunk_id": None,
        "url": result.get("url"),
        "title": result.get("title") or result.get("url"),
        "score": result.get("score"),
        "semantic_score": None,
        "keyword_score": None,
        "retrieval_method": f"web:{result.get('provider', 'unknown')}",
        "query": query,
        "suspected_injection": detect_injection(text),
    }


def source_label(evidence: dict[str, Any]) -> str:
    """Human-readable location of an evidence item (only uses stored metadata)."""
    if evidence.get("source_type") == "web":
        return f"{evidence.get('title') or 'Web page'} — {evidence.get('url')}"
    parts = [str(evidence.get("filename") or "document")]
    if evidence.get("page_number") is not None:
        parts.append(f"p. {evidence['page_number']}")
    if evidence.get("section"):
        parts.append(f"§ {truncate(str(evidence['section']), 60)}")
    return ", ".join(parts)


def build_context(evidence: list[dict[str, Any]], max_chars_per_item: int = 1500) -> str:
    """Render evidence for an LLM prompt, wrapped as untrusted data."""
    blocks = []
    for item in evidence:
        kind = "WEB" if item.get("source_type") == "web" else "DOCUMENT"
        label = f"{kind} | {source_label(item)}"
        blocks.append(wrap_untrusted(item["evidence_id"], truncate(item.get("text", ""), max_chars_per_item), label))
    return "\n\n".join(blocks) if blocks else "(no evidence retrieved)"


def extract_citation_ids(text: str) -> list[str]:
    """Return cited evidence IDs in order of first appearance."""
    seen: list[str] = []
    for match in CITATION_PATTERN.finditer(text or ""):
        for cid in _SINGLE_ID.findall(match.group(1)):
            if cid not in seen:
                seen.append(cid)
    return seen


def validate_citations(text: str, evidence: list[dict[str, Any]]) -> tuple[str, list[str], list[str]]:
    """Remove citations to unknown evidence IDs.

    Returns ``(cleaned_text, valid_ids, invalid_ids)``.
    """
    known = {e["evidence_id"] for e in evidence}
    valid: list[str] = []
    invalid: list[str] = []

    def _replace(match: re.Match[str]) -> str:
        ids = _SINGLE_ID.findall(match.group(1))
        kept = [i for i in ids if i in known]
        for i in ids:
            target = valid if i in known else invalid
            if i not in target:
                target.append(i)
        return f"[{', '.join(kept)}]" if kept else ""

    cleaned = CITATION_PATTERN.sub(_replace, text or "")
    return cleaned, valid, invalid


def filter_known_ids(ids: Any, evidence: list[dict[str, Any]]) -> list[str]:
    """Keep only evidence IDs that exist (for IDs returned in structured LLM output)."""
    known = {e["evidence_id"] for e in evidence}
    if not isinstance(ids, list):
        ids = [ids] if ids else []
    result = []
    for value in ids:
        value = str(value).strip().strip("[]")
        if value in known and value not in result:
            result.append(value)
    return result


def build_references(evidence: list[dict[str, Any]], cited_ids: list[str] | None = None) -> list[dict[str, Any]]:
    """Reference list built only from stored evidence metadata."""
    by_id = {e["evidence_id"]: e for e in evidence}
    ids = cited_ids if cited_ids is not None else list(by_id)
    references = []
    for cid in ids:
        item = by_id.get(cid)
        if item is None:
            continue
        references.append(
            {
                "evidence_id": cid,
                "source_type": item.get("source_type"),
                "label": source_label(item),
                "filename": item.get("filename"),
                "document_id": item.get("document_id"),
                "page_number": item.get("page_number"),
                "section": item.get("section"),
                "chunk_id": item.get("chunk_id"),
                "url": item.get("url"),
                "title": item.get("title"),
                "excerpt": truncate(item.get("text", ""), 280),
                "score": item.get("score"),
            }
        )
    return references
