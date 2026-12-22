"""Upload validation: extension, size, content sniffing and safe filenames."""

from __future__ import annotations

import re
import unicodedata
import uuid
from dataclasses import dataclass
from pathlib import Path

ALLOWED_EXTENSIONS: dict[str, str] = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".txt": "txt",
    ".md": "md",
    ".markdown": "md",
}


class FileValidationError(ValueError):
    """Raised when an uploaded file fails validation."""


@dataclass(frozen=True)
class ValidatedFile:
    original_name: str
    safe_name: str
    file_type: str
    size: int


def safe_filename(filename: str, max_length: int = 150) -> str:
    """Return a filesystem-safe filename (no directories, no traversal, ASCII only)."""
    name = Path(filename.replace("\\", "/")).name  # drop any directory components
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")
    name = re.sub(r"[^A-Za-z0-9._ -]", "_", name).strip(" .")
    name = re.sub(r"\s+", "_", name)
    if not name or name in {".", ".."}:
        name = f"file_{uuid.uuid4().hex[:8]}"
    stem, suffix = Path(name).stem, Path(name).suffix
    return f"{stem[: max_length - len(suffix)]}{suffix}"


def _sniff_ok(file_type: str, head: bytes) -> bool:
    """Check magic bytes so a renamed binary cannot masquerade as another type."""
    if file_type == "pdf":
        return head.lstrip()[:5] == b"%PDF-"
    if file_type == "docx":
        return head[:4] == b"PK\x03\x04"  # DOCX is a ZIP container
    # Text formats: reject obvious binaries (NUL bytes) and undecodable content.
    if b"\x00" in head:
        return False
    for encoding in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            head.decode(encoding)
            return True
        except UnicodeDecodeError:
            # A multi-byte UTF-8 sequence may be cut at the sniff boundary.
            try:
                head[:-3].decode(encoding)
                return True
            except UnicodeDecodeError:
                continue
    return False


def validate_upload(filename: str | None, content: bytes, max_bytes: int) -> ValidatedFile:
    """Validate an upload and return normalised metadata or raise ``FileValidationError``."""
    if not filename:
        raise FileValidationError("A filename is required.")
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise FileValidationError(f"Unsupported file type '{suffix or 'none'}'. Allowed: {allowed}.")
    size = len(content)
    if size == 0:
        raise FileValidationError("The uploaded file is empty.")
    if size > max_bytes:
        raise FileValidationError(
            f"File is too large ({size / 1_048_576:.1f} MB). Limit is {max_bytes / 1_048_576:.0f} MB."
        )
    file_type = ALLOWED_EXTENSIONS[suffix]
    if not _sniff_ok(file_type, content[:4096]):
        raise FileValidationError(f"File content does not match the '{suffix}' file type.")
    return ValidatedFile(
        original_name=Path(filename.replace("\\", "/")).name,
        safe_name=safe_filename(filename),
        file_type=file_type,
        size=size,
    )
