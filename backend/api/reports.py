"""Research report endpoints (list, view, download as Markdown/PDF, delete)."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlalchemy.orm import Session

from backend.database.database import get_db
from backend.database.models import Report, ResearchSession
from backend.schemas.report import ReportOut, ReportSummaryOut
from services.report_service import markdown_to_pdf
from utils.helpers import slugify

router = APIRouter(prefix="/api/reports", tags=["reports"])


def _get_or_404(db: Session, report_id: int) -> Report:
    report = db.get(Report, report_id)
    if report is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Report {report_id} not found")
    return report


@router.get("", response_model=list[ReportSummaryOut])
def list_reports(search: str | None = Query(default=None, max_length=200), db: Session = Depends(get_db)) -> list[ReportSummaryOut]:
    query = db.query(Report, ResearchSession.research_question).join(ResearchSession, Report.session_id == ResearchSession.id)
    if search:
        like = f"%{search.strip()}%"
        query = query.filter(Report.report_title.ilike(like) | ResearchSession.research_question.ilike(like))
    results = []
    for report, question in query.order_by(Report.created_at.desc()).all():
        item = ReportSummaryOut.model_validate(report)
        item.research_question = question
        item.reference_count = len(report.references or [])
        results.append(item)
    return results


@router.get("/{report_id}", response_model=ReportOut)
def get_report(report_id: int, db: Session = Depends(get_db)) -> ReportOut:
    report = _get_or_404(db, report_id)
    out = ReportOut.model_validate(report)
    out.research_question = report.session.research_question if report.session else None
    out.reference_count = len(report.references or [])
    return out


@router.get("/{report_id}/download")
def download_report(
    report_id: int, format: Literal["md", "pdf"] = Query(default="md"), db: Session = Depends(get_db)
) -> Response:
    report = _get_or_404(db, report_id)
    name = f"report_{report.id}_{slugify(report.report_title, 40)}"
    if format == "pdf":
        try:
            content = markdown_to_pdf(report.report_content, report.report_title)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"PDF export failed: {exc}") from exc
        return Response(
            content=content,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="{name}.pdf"'},
        )
    return Response(
        content=report.report_content.encode("utf-8"),
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{name}.md"'},
    )


@router.delete("/{report_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_report(report_id: int, db: Session = Depends(get_db)) -> Response:
    report = _get_or_404(db, report_id)
    db.delete(report)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
