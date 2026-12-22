"""Text normalisation and duplicate-content removal."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

from rag.document_loader import DocumentSection
from utils.helpers import sha256_text

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200f\u2028\u2029\ufeff]")
_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")
_SPACES = re.compile(r"[ \t\u00a0]+")
_MANY_NEWLINES = re.compile(r"\n{3,}")
_PAGE_NUMBER_LINE = re.compile(r"^\s*(page\s*)?\d{1,4}(\s*(of|/)\s*\d{1,4})?\s*$", re.IGNORECASE)


def clean_text(text: str) -> str:
    """Normalise unicode, remove control characters and collapse whitespace."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL_CHARS.sub("", text)
    text = _HYPHEN_BREAK.sub(r"\1\2", text)  # re-join words hyphenated across lines
    text = _SPACES.sub(" ", text)
    lines = [line.strip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = _MANY_NEWLINES.sub("\n\n", text)
    return text.strip()


def remove_repeated_lines(sections: list[DocumentSection], min_pages: int = 3) -> list[DocumentSection]:
    """Strip running headers/footers: short lines repeated on most pages (PDF only)."""
    paged = [s for s in sections if s.page_number is not None]
    if len(paged) < min_pages:
        return sections
    counts: Counter[str] = Counter()
    for section in paged:
        counts.update({line.strip() for line in section.text.split("\n") if line.strip()})
    threshold = max(min_pages, int(len(paged) * 0.6))
    repeated = {line for line, n in counts.items() if n >= threshold and len(line) <= 100}
    if not repeated:
        return sections
    result = []
    for section in sections:
        if section.page_number is None:
            result.append(section)
            continue
        kept = [line for line in section.text.split("\n") if line.strip() not in repeated]
        result.append(DocumentSection("\n".join(kept), section.page_number, section.section))
    return result


def clean_sections(sections: list[DocumentSection]) -> list[DocumentSection]:
    """Clean each section, drop empty ones, drop page-number lines and exact duplicates."""
    sections = remove_repeated_lines(sections)
    seen: set[str] = set()
    cleaned: list[DocumentSection] = []
    for section in sections:
        text = clean_text(section.text)
        text = "\n".join(line for line in text.split("\n") if not _PAGE_NUMBER_LINE.match(line)).strip()
        if len(text) < 2:
            continue
        digest = sha256_text(re.sub(r"\s+", " ", text.lower()))
        if digest in seen:
            continue
        seen.add(digest)
        cleaned.append(DocumentSection(text=text, page_number=section.page_number, section=section.section))
    return cleaned
