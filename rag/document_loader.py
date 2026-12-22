"""Text extraction for PDF, DOCX, TXT and Markdown files.

Each loader returns a list of :class:`DocumentSection` objects that preserve page
numbers (PDF) and section headings (DOCX / Markdown) so citations can point at
the exact location of a passage.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from backend.core.logging_config import get_logger

logger = get_logger(__name__)


class DocumentLoadError(RuntimeError):
    """Raised when a document cannot be parsed."""


@dataclass
class DocumentSection:
    text: str
    page_number: int | None = None
    section: str | None = None


@dataclass
class LoadedDocument:
    sections: list[DocumentSection]
    page_count: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def full_text(self) -> str:
        return "\n\n".join(s.text for s in self.sections)


# --------------------------------------------------------------------------- #
# PDF
# --------------------------------------------------------------------------- #


def load_pdf(path: Path) -> LoadedDocument:
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception as exc:  # noqa: BLE001
                raise DocumentLoadError("PDF is password protected.") from exc
        sections: list[DocumentSection] = []
        for index, page in enumerate(reader.pages, start=1):
            try:
                text = page.extract_text() or ""
            except Exception as exc:  # noqa: BLE001 - one bad page should not kill the file
                logger.warning("Failed to extract page %s of %s: %s", index, path.name, exc)
                text = ""
            sections.append(DocumentSection(text=text, page_number=index))
        meta: dict[str, Any] = {}
        if reader.metadata:
            if reader.metadata.title:
                meta["title"] = str(reader.metadata.title)
            if reader.metadata.author:
                meta["author"] = str(reader.metadata.author)
        return LoadedDocument(sections=sections, page_count=len(reader.pages), metadata=meta)
    except DocumentLoadError:
        raise
    except (PdfReadError, OSError, ValueError) as exc:
        raise DocumentLoadError(f"Could not read PDF: {exc}") from exc


# --------------------------------------------------------------------------- #
# DOCX
# --------------------------------------------------------------------------- #


def _table_to_text(table: Any) -> str:
    rows = []
    for row in table.rows:
        cells = [c.text.strip() for c in row.cells]
        # merged cells repeat their text; collapse consecutive duplicates
        deduped = [c for i, c in enumerate(cells) if i == 0 or c != cells[i - 1]]
        rows.append(" | ".join(deduped))
    return "\n".join(r for r in rows if r.strip(" |"))


def load_docx(path: Path) -> LoadedDocument:
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    try:
        document = docx.Document(str(path))
    except Exception as exc:  # noqa: BLE001 - python-docx raises many types
        raise DocumentLoadError(f"Could not read DOCX: {exc}") from exc

    try:
        blocks = list(document.iter_inner_content())
    except AttributeError:  # older python-docx
        blocks = list(document.paragraphs) + list(document.tables)

    sections: list[DocumentSection] = []
    current_heading: str | None = None
    buffer: list[str] = []

    def flush() -> None:
        if buffer:
            sections.append(DocumentSection(text="\n".join(buffer), section=current_heading))
            buffer.clear()

    for block in blocks:
        if isinstance(block, Paragraph):
            text = block.text.strip()
            if not text:
                continue
            style = (block.style.name if block.style is not None else "") or ""
            if style.lower().startswith(("heading", "title")):
                flush()
                current_heading = text[:200]
            buffer.append(text)
        elif isinstance(block, Table):
            table_text = _table_to_text(block)
            if table_text:
                buffer.append(table_text)
    flush()

    meta: dict[str, Any] = {}
    props = document.core_properties
    if props.title:
        meta["title"] = props.title
    if props.author:
        meta["author"] = props.author
    return LoadedDocument(sections=sections, page_count=None, metadata=meta)


# --------------------------------------------------------------------------- #
# Plain text / Markdown
# --------------------------------------------------------------------------- #


def _read_text(path: Path) -> str:
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise DocumentLoadError("Could not decode text file.")


def load_txt(path: Path) -> LoadedDocument:
    return LoadedDocument(sections=[DocumentSection(text=_read_text(path))])


_MD_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


def load_markdown(path: Path) -> LoadedDocument:
    text = _read_text(path)
    sections: list[DocumentSection] = []
    heading: str | None = None
    buffer: list[str] = []
    in_code = False
    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
        match = None if in_code else _MD_HEADING.match(line)
        if match:
            if any(b.strip() for b in buffer):
                sections.append(DocumentSection(text="\n".join(buffer), section=heading))
            buffer = [match.group(2)]
            heading = match.group(2)[:200]
        else:
            buffer.append(line)
    if any(b.strip() for b in buffer):
        sections.append(DocumentSection(text="\n".join(buffer), section=heading))
    return LoadedDocument(sections=sections)


_LOADERS = {"pdf": load_pdf, "docx": load_docx, "txt": load_txt, "md": load_markdown}


def load_document(path: Path, file_type: str) -> LoadedDocument:
    """Load ``path`` using the loader for ``file_type`` (pdf, docx, txt, md)."""
    loader = _LOADERS.get(file_type)
    if loader is None:
        raise DocumentLoadError(f"Unsupported file type: {file_type}")
    if not path.exists():
        raise DocumentLoadError(f"File not found: {path.name}")
    return loader(path)
