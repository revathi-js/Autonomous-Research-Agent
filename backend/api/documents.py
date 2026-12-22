"""Document library endpoints."""

from __future__ import annotations

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, Query, Response, UploadFile, status
from fastapi.responses import JSONResponse
from sqlalchemy import or_
from sqlalchemy.orm import Session

from backend.core.config import get_settings
from backend.database.database import get_db
from backend.database.models import Document
from backend.schemas.document import DocumentListOut, DocumentOut, UploadResultOut
from services import document_service
from utils.file_validation import FileValidationError

router = APIRouter(prefix="/api/documents", tags=["documents"])


def _get_or_404(db: Session, document_id: int) -> Document:
    document = db.get(Document, document_id)
    if document is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Document {document_id} not found")
    return document


@router.post("/upload", response_model=UploadResultOut, status_code=status.HTTP_201_CREATED)
async def upload_document(
    background: BackgroundTasks, file: UploadFile = File(...), db: Session = Depends(get_db)
) -> UploadResultOut | JSONResponse:
    """Upload a PDF/DOCX/TXT/MD file. Processing (chunking + embedding) runs in the background."""
    limit = get_settings().max_upload_bytes
    content = await file.read(limit + 1)
    try:
        document = document_service.store_upload(db, file.filename, content)
    except FileValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except document_service.DuplicateDocumentError as exc:
        return JSONResponse(
            status_code=status.HTTP_409_CONFLICT,
            content={
                "detail": str(exc),
                "document": DocumentOut.model_validate(exc.document).model_dump(mode="json"),
            },
        )
    background.add_task(document_service.process_document, document.id)
    return UploadResultOut(
        document=DocumentOut.model_validate(document), message="Upload accepted; processing started."
    )


@router.get("", response_model=DocumentListOut)
def list_documents(
    search: str | None = Query(default=None, max_length=200),
    status_filter: str | None = Query(default=None, alias="status"),
    db: Session = Depends(get_db),
) -> DocumentListOut:
    query = db.query(Document)
    if search:
        like = f"%{search.strip()}%"
        query = query.filter(or_(Document.filename.ilike(like), Document.file_type.ilike(like)))
    if status_filter:
        query = query.filter(Document.processing_status == status_filter)
    items = query.order_by(Document.upload_date.desc()).all()
    return DocumentListOut(items=[DocumentOut.model_validate(d) for d in items], total=len(items))


@router.get("/{document_id}", response_model=DocumentOut)
def get_document(document_id: int, db: Session = Depends(get_db)) -> DocumentOut:
    return DocumentOut.model_validate(_get_or_404(db, document_id))


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(document_id: int, db: Session = Depends(get_db)) -> Response:
    document = _get_or_404(db, document_id)
    if document.processing_status == "processing":
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Document is still being processed.")
    document_service.delete_document(db, document)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/{document_id}/reprocess", response_model=DocumentOut, status_code=status.HTTP_202_ACCEPTED)
def reprocess_document(document_id: int, background: BackgroundTasks, db: Session = Depends(get_db)) -> DocumentOut:
    """Re-run extraction/chunking/embedding (e.g. after changing chunk size or embedding model)."""
    document = _get_or_404(db, document_id)
    document.processing_status = "pending"
    db.commit()
    background.add_task(document_service.process_document, document.id)
    return DocumentOut.model_validate(document)


@router.post("/reindex", response_model=DocumentListOut, status_code=status.HTTP_202_ACCEPTED)
def reindex_all(background: BackgroundTasks, db: Session = Depends(get_db)) -> DocumentListOut:
    """Reprocess every document with the current settings."""
    documents = db.query(Document).filter(Document.processing_status != "processing").all()
    for document in documents:
        document.processing_status = "pending"
    db.commit()
    for document in documents:
        background.add_task(document_service.process_document, document.id)
    return DocumentListOut(items=[DocumentOut.model_validate(d) for d in documents], total=len(documents))
