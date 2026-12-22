"""Recursive, overlap-aware text chunking that keeps source metadata on each chunk."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from rag.document_loader import DocumentSection

DEFAULT_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", "")


@dataclass
class Chunk:
    chunk_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


def _split_recursive(text: str, size: int, separators: tuple[str, ...]) -> list[str]:
    if len(text) <= size:
        return [text]
    sep = next((s for s in separators if s == "" or s in text), "")
    if sep == "":
        return [text[i : i + size] for i in range(0, len(text), size)]
    raw = text.split(sep)
    # Keep the separator attached so sentences/paragraphs are not glued together.
    parts = [p + sep for p in raw[:-1]] + [raw[-1]]
    remaining = separators[separators.index(sep) + 1 :]
    pieces: list[str] = []
    for part in parts:
        if not part:
            continue
        if len(part) <= size:
            pieces.append(part)
        else:
            pieces.extend(_split_recursive(part, size, remaining))
    return pieces


def _merge(pieces: list[str], size: int, overlap: int) -> list[str]:
    chunks: list[str] = []
    window: list[str] = []
    length = 0
    for piece in pieces:
        if window and length + len(piece) > size:
            chunks.append("".join(window).strip())
            # Drop pieces from the front until only `overlap` characters remain
            # and there is room for the next piece.
            while window and (length > overlap or length + len(piece) > size):
                length -= len(window[0])
                window.pop(0)
        window.append(piece)
        length += len(piece)
    if window:
        chunks.append("".join(window).strip())
    return [c for c in chunks if c]


def split_text(text: str, chunk_size: int = 1000, chunk_overlap: int = 150) -> list[str]:
    """Split ``text`` into chunks of at most ``chunk_size`` characters with overlap."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size")
    text = text.strip()
    if not text:
        return []
    return _merge(_split_recursive(text, chunk_size, DEFAULT_SEPARATORS), chunk_size, chunk_overlap)


def chunk_sections(
    sections: list[DocumentSection],
    *,
    document_id: int,
    filename: str,
    file_type: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[Chunk]:
    """Chunk every section separately so page/section metadata stays accurate."""
    chunks: list[Chunk] = []
    for section in sections:
        for piece in split_text(section.text, chunk_size, chunk_overlap):
            index = len(chunks)
            metadata: dict[str, Any] = {
                "document_id": document_id,
                "filename": filename,
                "file_type": file_type,
                "chunk_index": index,
                "char_count": len(piece),
            }
            # ChromaDB metadata values cannot be None: only add known values.
            if section.page_number is not None:
                metadata["page_number"] = section.page_number
            if section.section:
                metadata["section"] = section.section
            chunks.append(Chunk(chunk_id=f"doc{document_id}-c{index}", text=piece, metadata=metadata))
    return chunks
