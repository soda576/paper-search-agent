"""Render one checked study version locally. No shell, template evaluation or model calls."""

import csv
import json
import re
from functools import cache
from html import escape
from io import BytesIO, StringIO
from pathlib import Path
from uuid import UUID
from zipfile import ZIP_DEFLATED, ZipFile

from paper_search.research.dialog import StudyResult
from paper_search.research.models import JobKind

CONTENT_TYPES = {
    "md": "text/markdown", "pdf": "application/pdf", "tex": "application/x-tex",
    "bib": "application/x-bibtex", "csv": "text/csv", "matrix": "text/csv", "zip": "application/zip",
}

_SYMBOLS = dict(zip(
    "αβγδεζηθικλμνξπρστυφχψωΓΔΘΛΞΠΣΥΦΨΩ≤≥≠≈→←±×∞",
    ("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi pi rho sigma tau "
     "upsilon phi chi psi omega Gamma Delta Theta Lambda Xi Pi Sigma Upsilon Phi Psi Omega "
     "leq geq neq approx rightarrow leftarrow pm times infty").split(), strict=True,
))


def _tex(value):
    specials = {"\\": r"\textbackslash{}", "^": r"\textasciicircum{}", "~": r"\textasciitilde{}",
                "²": r"\textsuperscript{2}", "³": r"\textsuperscript{3}", "−": r"\ensuremath{-}"}
    specials.update({char: "\\ensuremath{\\" + command + "}" for char, command in _SYMBOLS.items()})
    return "".join(specials.get(c, "\\" + c if c in "#$%&_{}" else c) for c in " ".join(value.split()))


def _bib(papers, numbers):
    entries = []
    for pid, paper in papers.items():
        fields = {"title": paper.title, "author": " and ".join(paper.authors), "year": paper.year,
                  "doi": paper.doi, "eprint": paper.arxiv_id, "journal": paper.venue}
        lines = [f"  {key} = {{{_tex(str(value))}}}" for key, value in fields.items() if value]
        entries.append(f"@misc{{paper{numbers[pid]},\n" + ",\n".join(lines) + "\n}")
    return "\n\n".join(entries) + "\n"


def _csv_cell(value):
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def _matrix(result, repository):
    out = StringIO(newline="")
    writer = csv.writer(out)
    cols = result.matrix.columns
    writer.writerow(map(_csv_cell, ["论文序号", "论文", *cols, *(f"{c} · 来源" for c in cols)]))
    cells = {(b.citations[0].paper_id, b.heading): b for b in result.paragraphs}
    for pid in result.matrix.paper_ids:
        paper = repository.paper(pid).candidate
        row = [result.paper_numbers[pid], paper.title]
        sources = []
        for col in cols:
            block = cells.get((pid, col))
            row.append(("推论 · " if block.inference else "") + block.text if block else "")
            labels = [f"第 {c.page} 页" if c.page else "摘要" for c in block.citations] if block else []
            sources.append("、".join(dict.fromkeys(labels)))
        writer.writerow(map(_csv_cell, row + sources))
    return out.getvalue().encode("utf-8-sig")


def _evidence(result, papers, numbers):
    out = StringIO(newline="")
    writer = csv.writer(out)
    writer.writerow(["段落", "标题", "类型", "论点", "论文序号", "论文", "DOI", "arXiv", "依据",
                     "页码", "原文", "文档 ID", "起点", "终点"])
    for i, block in enumerate(result.paragraphs, 1):
        for cite in block.citations:
            paper = papers[cite.paper_id]
            row = [i, block.heading, "推论" if block.inference else "文献", block.text,
                   numbers[cite.paper_id],
                   paper.title, paper.doi, paper.arxiv_id, "原文" if cite.document_id else "摘要",
                   cite.page, cite.quote, cite.document_id, cite.start, cite.end]
            writer.writerow(map(_csv_cell, row))
    return out.getvalue().encode("utf-8-sig")


def _blocks(result, papers, numbers):
    previous = None
    for i, block in enumerate(result.paragraphs):
        section = (block.heading, block.inference)
        if result.evidence_start is not None and i >= result.evidence_start:
            if i == result.evidence_start:
                yield "heading", "逐篇依据"
            pid = block.citations[0].paper_id
            yield "heading", f"[{numbers[pid]}] {papers[pid].title}"
        elif block.heading and (result.matrix or section != previous):
            label = f"[{numbers[block.citations[0].paper_id]}] " if result.matrix else ""
            yield "heading", label + block.heading
        previous = section
        markers = dict.fromkeys(
            f"[{numbers[c.paper_id]} · " + (f"第 {c.page} 页]" if c.page else "摘要]")
            for c in block.citations
        )
        yield "body", ("推论 · " if block.inference else "") + block.text
        yield "meta", "  ".join(markers)
    if result.gaps:
        yield "heading", "证据范围"
        for gap in result.gaps:
            yield "meta", gap
    yield "heading", "参考文献"
    for pid, paper in papers.items():
        parts = [", ".join(paper.authors), paper.title, paper.venue, str(paper.year or ""),
                 f"DOI {paper.doi}" if paper.doi else (f"arXiv {paper.arxiv_id}" if paper.arxiv_id else "")]
        yield "reference", f"[{numbers[pid]}] " + " · ".join(s for s in parts if s)


@cache
def _pdf_font():
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.cidfonts import UnicodeCIDFont
    from reportlab.pdfbase.ttfonts import TTFont

    # Embed only the glyphs actually used by the user's report.
    path = Path("/System/Library/Fonts/STHeiti Light.ttc")
    if path.is_file():
        pdfmetrics.registerFont(TTFont("StudyHeiti", str(path), subfontIndex=1))
        return "StudyHeiti"
    pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
    return "STSong-Light"


def _pdf(title, blocks):
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import Paragraph, SimpleDocTemplate

    out = BytesIO()
    face = _pdf_font()
    styles = {
        "title": (20, 29, 0, "#152543"),
        "heading": (13, 20, 12, "#162f57"),
        "body": (10.5, 18, 4, "#202d45"),
        "meta": (9, 15, 3, "#345f9d"),
        "reference": (9, 15, 6, "#455771"),
    }

    def paragraph(kind, text):
        size, leading, gap, color = styles[kind]
        style = ParagraphStyle(
            kind,
            fontName=face,
            fontSize=size,
            leading=leading,
            textColor=color,
            wordWrap="CJK",
            spaceBefore=gap,
            keepWithNext=kind in ("heading", "title", "body"),
        )
        return Paragraph(escape(text), style)

    def decorate(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica-Bold", 10)
        canvas.setFillColorRGB(.10, .26, .67)
        canvas.drawString(56, A4[1] - 43, "ScholarOwl")
        canvas.setFont("Helvetica", 9)
        canvas.drawRightString(A4[0] - 56, A4[1] - 43, "PAPER RESEARCH")
        canvas.setStrokeColorRGB(.80, .85, .91)
        canvas.line(56, A4[1] - 52, A4[0] - 56, A4[1] - 52)
        canvas.drawRightString(A4[0] - 56, 32, str(doc.page))
        canvas.restoreState()

    doc = SimpleDocTemplate(out, pagesize=A4, author="ScholarOwl", title=title,
                            leftMargin=50, rightMargin=50, topMargin=64, bottomMargin=54)
    doc.build([paragraph("title", title), *(paragraph(*b) for b in blocks)],
              onFirstPage=decorate, onLaterPages=decorate)
    return out.getvalue()


def export_study(result: StudyResult, repository, fmt: str) -> bytes:
    if fmt == "matrix":
        return _matrix(result, repository)
    ids = dict.fromkeys(c.paper_id for b in result.paragraphs for c in b.citations)
    numbers = {pid: result.paper_numbers.get(pid, i) for i, pid in enumerate(ids, 1)}
    papers = {pid: repository.paper(pid).candidate for pid in sorted(ids, key=numbers.__getitem__)}
    if fmt == "bib":
        return _bib(papers, numbers).encode()
    if fmt == "csv":
        return _evidence(result, papers, numbers)
    blocks = _blocks(result, papers, numbers)
    if fmt == "pdf":
        return _pdf(result.title, blocks)
    if fmt == "tex":
        lines = [r"\documentclass[UTF8]{ctexart}", r"\usepackage[margin=25mm]{geometry}",
                 r"\setlength{\emergencystretch}{3em}", r"\setlength{\parskip}{.3em}",
                 r"\begin{document}", r"\section*{" + _tex(result.title) + "}"]
        for kind, text in blocks:
            value = _tex(text)
            if kind == "heading":
                level = r"\subsubsection*{" if text.startswith("[") else r"\subsection*{"
                lines.append(level + value + "}")
            elif kind == "reference":
                lines.append(r"{\small\raggedright\hangindent=2em\noindent " + value + r"\par}")
            elif kind == "meta":
                lines.append(r"{\small " + value + r"\par}")
            else:
                lines.append(value + r"\par")
        lines.append(r"\end{document}")
        return "\n".join(lines).encode()

    def literal(text):
        return re.sub(r"([\\`*_{}\[\]()#+!|])", r"\\\1", escape(" ".join(text.split()), quote=False))

    lines = ["# " + literal(result.title)]
    for kind, text in blocks:
        lines.append(("## " if kind == "heading" else "") + literal(text))
    return ("\n\n".join(lines) + "\n").encode()


def export_sequence(repository, job_id: UUID) -> bytes | None:
    """Follow only the exact results that produced this version, including after a retry."""
    final = repository.job_input(job_id)
    order = final.get("sequence") or []
    if not 2 <= len(order) <= 3 or final["stage"] != len(order) - 1:
        return None
    versions = []
    for i in reversed(range(len(order))):
        step = repository.job_input(job_id)
        saved = repository.load_result(job_id)
        if (not step or not saved or saved[0] != JobKind.DIALOG or step.get("stage") != i
                or any(step[k] != final[k] for k in ("topic_id", "question", "sequence", "paper_ids"))):
            return None
        result = StudyResult.model_validate(saved[1])
        kind = "matrix" if result.matrix else result.format
        if kind != order[i] or result.evidence_start == 0:
            return None
        versions.append((f"{i + 1:02d}-{kind}", result))
        if i:
            job_id = UUID(step["parent_id"])

    out = BytesIO()
    entries = []
    with ZipFile(out, "w", compression=ZIP_DEFLATED) as archive:
        for name, result in reversed(versions):
            entries.append({"file": name, "title": result.title, "state": result.state, "gaps": result.gaps})
            for fmt in (["matrix"] if result.matrix else ["pdf", "md", "tex", "bib"]):
                suffix = "csv" if fmt == "matrix" else fmt
                archive.writestr(f"{name}.{suffix}", export_study(result, repository, fmt))
            archive.writestr(f"{name}-sources.csv", export_study(result, repository, "csv"))
        manifest = {"question": final["question"], "outputs": entries}
        archive.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
    return out.getvalue()
