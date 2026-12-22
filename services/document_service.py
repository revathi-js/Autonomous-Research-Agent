"""Document library operations: upload, process, delete, reprocess."""

from __future__ import annotations

import uuid
from pathlib import Path

from sqlalchemy.orm import Session

from backend.core.config import get_settings
from backend.core.logging_config import get_logger
from backend.core.security import ensure_within
from backend.database.database import session_scope
from backend.database.models import Document
from rag.pipeline import IngestionError, IngestionPipeline, resolve_store
from utils.file_validation import validate_upload
from utils.helpers import sha256_bytes, truncate

logger = get_logger(__name__)


class DuplicateDocumentError(Exception):
    def __init__(self, document: Document) -> None:
        super().__init__(f"Document already uploaded as #{document.id} ({document.filename})")
        self.document = document


def store_upload(db: Session, filename: str | None, content: bytes) -> Document:
    """Validate and save an upload, creating a ``pending`` document row.

    Raises ``FileValidationError`` or ``DuplicateDocumentError``.
    """
    settings = get_settings()
    validated = validate_upload(filename, content, settings.max_upload_bytes)
    digest = sha256_bytes(content)
    existing = db.query(Document).filter_by(content_hash=digest).first()
    if existing is not None:
        raise DuplicateDocumentError(existing)

    upload_dir = settings.upload_dir
    upload_dir.mkdir(parents=True, exist_ok=True)
    target = ensure_within(upload_dir, upload_dir / f"{uuid.uuid4().hex[:12]}_{validated.safe_name}")
    target.write_bytes(content)

    document = Document(
        filename=validated.original_name[:255],
        file_type=validated.file_type,
        file_path=str(target),
        file_size=validated.size,
        processing_status="pending",
        content_hash=digest,
    )
    db.add(document)
    db.commit()
    db.refresh(document)
    return document


def process_document(document_id: int) -> None:
    """Extract → clean → chunk → embed → store. Updates status; never raises."""
    settings = get_settings()
    with session_scope() as db:
        document = db.get(Document, document_id)
        if document is None:
            return
        document.processing_status = "processing"
        document.error_message = None
        path, file_type, filename = Path(document.file_path), document.file_type, document.filename

    try:
        ensure_within(settings.upload_dir, path)
        result = IngestionPipeline(settings).ingest(
            document_id=document_id, path=path, file_type=file_type, filename=filename
        )
        status, error = "completed", None
    except (IngestionError, ValueError) as exc:
        result, status, error = None, "failed", str(exc)
    except Exception as exc:  # noqa: BLE001 - surface any failure as a status, not a crash
        logger.exception("Processing failed for document %s", document_id)
        result, status, error = None, "failed", f"{type(exc).__name__}: {exc}"

    with session_scope() as db:
        document = db.get(Document, document_id)
        if document is None:
            return
        document.processing_status = status
        document.error_message = truncate(error, 1000) if error else None
        if result is not None:
            document.chunk_count = result.chunk_count
            document.page_count = result.page_count
            document.embedding_model = settings.embedding_model


def delete_document(db: Session, document: Document) -> None:
    """Delete vectors, the stored file and the DB row."""
    settings = get_settings()
    try:
        resolve_store(settings).delete_document(document.id)
    except Exception as exc:  # noqa: BLE001 - still remove the record
        logger.warning("Vector deletion failed for document %s: %s", document.id, exc)
    try:
        path = ensure_within(settings.upload_dir, Path(document.file_path))
        path.unlink(missing_ok=True)
    except (ValueError, OSError) as exc:
        logger.warning("File deletion skipped for document %s: %s", document.id, exc)
    db.delete(document)
    db.commit()
