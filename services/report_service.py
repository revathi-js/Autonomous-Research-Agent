"""Report assembly (Markdown) and export (Markdown / PDF).

LLM-written prose is merged with deterministic sections (methodology, evidence
table, references). All citations are validated against the evidence store; the
reference list is derived only from real retrieved evidence.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.core.logging_config import get_logger
from services.citation_service import build_references, validate_citations
from workflows.state import ResearchState, all_evidence

logger = get_logger(__name__)

_ID_ORDER = re.compile(r"([DW])(\d+)")


def _sort_ids(ids: list[str]) -> list[str]:
    def key(value: str) -> tuple[int, int]:
        m = _ID_ORDER.fullmatch(value)
        return (0 if m and m.group(1) == "D" else 1, int(m.group(2)) if m else 0)

    return sorted(set(ids), key=key)


def _cell(value: Any) -> str:
    return str(value or "").replace("|", "\\|").replace("\n", " ").strip()


def _methodology(state: ResearchState) -> str:
    """Plain-language description of what was actually done (derived from the workflow state)."""
    evidence = state.get("evidence") or []
    web = state.get("web_evidence") or []
    statuses = state.get("agent_status") or {}
    doc_scope = state.get("document_ids") or []
    scope = f"{len(doc_scope)} selected document(s)" if doc_scope else "all documents in your library"
    rounds = state.get("iteration", 0) + 1
    lines = [
        f"- The question was broken down into {len(state.get('subquestions') or [])} focused sub-question(s).",
        f"- {len(state.get('executed_queries') or [])} searches were run across {scope}, "
        f"collecting {len(evidence)} relevant passage(s)"
        + (f" over {rounds} search rounds." if rounds > 1 else "."),
    ]
    if state.get("web_enabled"):
        lines.append(f"- The web was also searched: {len(web)} external source(s) found (labelled W#, kept separate from your documents).")
    else:
        lines.append("- Only your uploaded documents were used (no web search).")
    if statuses.get("analysis") == "completed":
        lines.append("- The passages were compared to identify key facts, agreements, contradictions and gaps.")
    if statuses.get("verification") == "completed":
        lines.append("- Each key claim was fact-checked against the passage it cites.")
    return "\n".join(lines)


def _comparison_table(table: dict[str, Any]) -> str:
    columns = [_cell(c) for c in (table or {}).get("columns") or []]
    rows = [r for r in (table or {}).get("rows") or [] if isinstance(r, list)]
    if len(columns) < 2 or not rows:
        return ""
    out = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for row in rows[:20]:
        cells = [_cell(c) for c in row][: len(columns)]
        cells += [""] * (len(columns) - len(cells))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


MODE_LABELS = {"standard": "Standard", "deep": "In-depth", "comparison": "Document comparison"}
STEP_NAMES = {
    "planner": "planning",
    "retrieval": "document search",
    "web_research": "web search",
    "analysis": "analysis",
    "verification": "fact-checking",
}


def assemble_report(state: ResearchState, sections: dict[str, Any]) -> dict[str, Any]:
    """Build the final 12-section Markdown report and its validated references."""
    evidence = all_evidence(state)
    invalid: list[str] = []
    cited: list[str] = []

    def clean(text: str) -> str:
        cleaned, valid_ids, invalid_ids = validate_citations(text or "", evidence)
        cited.extend(valid_ids)
        invalid.extend(i for i in invalid_ids if i not in invalid)
        return cleaned.strip()

    title = re.sub(r"\[[DW]\d+(?:,\s*[DW]\d+)*\]", "", str(sections.get("title") or "Research Report")).strip()
    plan = state.get("plan") or {}
    analysis = state.get("analysis") or {}
    verification = state.get("verification") or {}
    md: list[str] = [f"# {title}", ""]
    md.append(
        f"*Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} · "
        f"{MODE_LABELS.get(state.get('mode', 'standard'), 'Standard')} research*"
    )

    md += ["", "## 1. Executive Summary", "", clean(sections.get("executive_summary", "")) or "_Not available._"]
    md += ["", "## 2. Research Objective", "", str(plan.get("objective") or state["question"])]
    md += ["", "## 3. Research Questions", "", f"**Main question:** {state['question']}", ""]
    md += [f"{i}. {q}" for i, q in enumerate(state.get("subquestions") or [state["question"]], start=1)]
    md += ["", "## 4. Methodology", "", _methodology(state)]

    findings = [clean(f) for f in sections.get("key_findings") or []]
    md += ["", "## 5. Key Findings", ""]
    md += [f"- {f}" for f in findings if f] or ["_No findings could be established from the evidence._"]

    md += ["", "## 6. Detailed Analysis", "", clean(sections.get("detailed_analysis", "")) or "_Not available._"]
    insights = analysis.get("insights") or []
    if insights:
        md += ["", "**Analytical insights (interpretation, not direct evidence):**", ""]
        md += [f"- {clean(i)}" for i in insights]

    md += ["", "## 7. Comparison of Findings", ""]
    table = _comparison_table(sections.get("comparison_table") or {})
    if table:
        md += [clean(table), ""]
    comparisons = analysis.get("comparisons") or []
    if comparisons:
        md += ["| Aspect | Agreements | Disagreements | Sources |", "|---|---|---|---|"]
        for c in comparisons:
            ids = c.get("evidence_ids") or []
            cited.extend(ids)
            md.append(f"| {_cell(c['aspect'])} | {_cell(c['agreements'])} | {_cell(c['disagreements'])} | {', '.join(ids)} |")
    contradictions = analysis.get("contradictions") or []
    if contradictions:
        md += ["", "**Contradictions detected:**", ""]
        for c in contradictions:
            ids = c.get("evidence_ids") or []
            cited.extend(ids)
            md.append(f"- {c['description']}" + (f" [{', '.join(ids)}]" if ids else ""))
    if not (table or comparisons or contradictions):
        md.append("_No comparable viewpoints or contradictions were identified._")

    md += ["", "## 8. Evidence and Citations", ""]
    claims = verification.get("claims") or []
    if claims:
        md += ["| # | Claim | Verdict | Confidence | Supporting evidence |", "|---|---|---|---|---|"]
        for i, c in enumerate(claims, start=1):
            ids = c.get("supporting_evidence_ids") or []
            cited.extend(ids)
            md.append(
                f"| {i} | {_cell(c['claim'])} | {c['verdict'].replace('_', ' ')} | {c['confidence']} | "
                f"{', '.join(ids) or '—'} |"
            )
        md += ["", "_Confidence is derived from the verdict and the number of independent supporting passages._"]
    else:
        md.append("_Claim verification was not available for this report._")

    limitations = [clean(item) for item in sections.get("limitations") or []]
    unsupported = [c for c in claims if c["verdict"] in ("unsupported", "conflicting", "unverified")]
    if unsupported:
        limitations.append(f"{len(unsupported)} claim(s) could not be fully verified against the evidence.")
    if analysis.get("information_gaps"):
        limitations += [f"Information gap: {g}" for g in analysis["information_gaps"]]
    if not state.get("web_enabled"):
        limitations.append("Web research was disabled; findings rely solely on the uploaded documents.")
    if state.get("agent_errors"):
        limitations += [
            f"The {STEP_NAMES.get(agent, agent)} step could not be completed, so this report may be less complete."
            for agent in state["agent_errors"]
        ]
    md += ["", "## 9. Limitations", ""]
    md += [f"- {item}" for item in limitations if item] or ["- None identified."]

    md += ["", "## 10. Conclusion", "", clean(sections.get("conclusion", "")) or "_Not available._"]

    if invalid:
        md += ["", f"> Note: {len(invalid)} reference(s) that didn't match any retrieved source were removed from this report."]

    cited_ids = _sort_ids([c for c in cited if c in {e['evidence_id'] for e in evidence}])
    references = build_references(evidence, cited_ids)
    md += ["", "## 11. References", ""]
    if references:
        for ref in references:
            kind = "Web" if ref["source_type"] == "web" else "Document"
            md.append(f"- **[{ref['evidence_id']}]** ({kind}) {ref['label']}  \n  > {_cell(ref['excerpt'])}")
    else:
        md.append("_No sources were cited._")

    return {
        "title": title,
        "markdown": "\n".join(md).strip() + "\n",
        "references": references,
        "cited_ids": cited_ids,
        "invalid_citations": invalid,
        "sections": sections,
    }


# --------------------------------------------------------------------------- #
# Export
# --------------------------------------------------------------------------- #

_FONT_CANDIDATES: list[dict[str, str]] = [
    {  # Windows
        "": r"C:\Windows\Fonts\arial.ttf",
        "B": r"C:\Windows\Fonts\arialbd.ttf",
        "I": r"C:\Windows\Fonts\ariali.ttf",
        "BI": r"C:\Windows\Fonts\arialbi.ttf",
    },
    {  # Debian/Ubuntu
        "": "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "B": "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "I": "/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf",
        "BI": "/usr/share/fonts/truetype/dejavu/DejaVuSans-BoldOblique.ttf",
    },
    {  # macOS
        "": "/Library/Fonts/Arial Unicode.ttf",
        "B": "/Library/Fonts/Arial Unicode.ttf",
        "I": "/Library/Fonts/Arial Unicode.ttf",
        "BI": "/Library/Fonts/Arial Unicode.ttf",
    },
]


def _setup_font(pdf: Any) -> tuple[str, bool]:
    """Register a Unicode TTF font if one is available; return (family, unicode_ok)."""
    for fonts in _FONT_CANDIDATES:
        if all(Path(p).exists() for p in fonts.values()):
            for style, path in fonts.items():
                pdf.add_font("ReportFont", style=style, fname=path)
            return "ReportFont", True
    return "helvetica", False


def _latin1(text: str) -> str:
    replacements = {"\u2014": "-", "\u2013": "-", "\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"',
                    "\u2026": "...", "\u2192": "->", "\u00a7": "S.", "\u00b7": "-", "\u2022": "-"}
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    return text.encode("latin-1", "replace").decode("latin-1")


def markdown_to_pdf(markdown_text: str, title: str = "Research Report") -> bytes:
    """Render Markdown to PDF with fpdf2 (HTML renderer, plain-text fallback)."""
    import markdown as md_lib
    from fpdf import FPDF

    def new_pdf() -> tuple[Any, str, bool]:
        pdf = FPDF(format="A4")
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.set_title(title[:200])
        pdf.set_creator("AI-Powered Autonomous Research Agent")
        family, unicode_ok = _setup_font(pdf)
        pdf.add_page()
        pdf.set_font(family, size=10)
        return pdf, family, unicode_ok

    pdf, family, unicode_ok = new_pdf()
    text = markdown_text if unicode_ok else _latin1(markdown_text)
    text = re.sub(r"[\U0001F000-\U0001FFFF\u2600-\u27BF\uFE0F]", "", text)  # emoji: no glyphs in fonts
    try:
        html = md_lib.markdown(text, extensions=["tables", "sane_lists"])
        html = html.replace("<blockquote>", "<blockquote><i>").replace("</blockquote>", "</i></blockquote>")
        html = re.sub(r"<table>", '<table border="1" width="100%">', html)
        html = re.sub(r"</?code>", "", html)
        pdf.write_html(html, font_family=family)
        return bytes(pdf.output())
    except Exception as exc:  # noqa: BLE001 - complex HTML may not be supported; fall back
        logger.warning("HTML PDF rendering failed (%s); using plain-text fallback", exc)
        pdf, family, unicode_ok = new_pdf()
        plain = text if unicode_ok else _latin1(text)
        for line in plain.splitlines():
            stripped = line.strip()
            if stripped.startswith("#"):
                pdf.set_font(family, style="B", size=13)
                pdf.multi_cell(0, 7, stripped.lstrip("#").strip(), new_x="LMARGIN", new_y="NEXT")
                pdf.set_font(family, size=10)
            elif re.fullmatch(r"\|?[-| :]+\|?", stripped or "x"):
                continue
            else:
                pdf.multi_cell(0, 5, stripped.replace("**", "") or " ", new_x="LMARGIN", new_y="NEXT")
        return bytes(pdf.output())


def save_report_markdown(report_dir: Path, report_id: int, title: str, markdown_text: str) -> Path:
    """Persist a copy of the report Markdown on disk (data/reports)."""
    from utils.helpers import slugify

    report_dir.mkdir(parents=True, exist_ok=True)
    path = report_dir / f"report_{report_id}_{slugify(title, 40)}.md"
    path.write_text(markdown_text, encoding="utf-8")
    return path
