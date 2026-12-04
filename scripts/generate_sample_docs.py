#!/usr/bin/env python3
"""Render sample-docs/source/*.md into the PDF / DOCX / TXT files that are uploaded to Azure Blob Storage.

Run in a throwaway container (no local installs needed):
    docker run --rm -v "${PWD}:/work" -w /work python:3.12-slim sh -c \
        "pip install -q reportlab==4.2.5 python-docx==1.1.2 && python scripts/generate_sample_docs.py"

Source format: front-matter `output:`, `# title`, `## heading`, `- bullet`, paragraphs,
and `<<<PAGEBREAK>>>` to force a new page (so page-level citations are meaningful).
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "sample-docs" / "source"
OUT = ROOT / "sample-docs"
PAGEBREAK = "<<<PAGEBREAK>>>"


def parse(md: str) -> tuple[str, list[tuple[str, str]]]:
    m = re.match(r"^---\s*\noutput:\s*(.+?)\s*\n---\s*\n", md)
    output = m.group(1)
    blocks: list[tuple[str, str]] = []
    for line in md[m.end():].splitlines():
        line = line.rstrip()
        if not line:
            continue
        if line == PAGEBREAK:
            blocks.append(("pagebreak", ""))
        elif line.startswith("## "):
            blocks.append(("h2", line[3:]))
        elif line.startswith("# "):
            blocks.append(("h1", line[2:]))
        elif line.startswith("- "):
            blocks.append(("bullet", line[2:]))
        else:
            blocks.append(("p", line))
    return output, blocks


def to_pdf(blocks, path: Path) -> None:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import ListFlowable, ListItem, PageBreak, Paragraph, SimpleDocTemplate, Spacer

    styles = getSampleStyleSheet()
    story, bullets = [], []

    def flush():
        if bullets:
            story.append(ListFlowable([ListItem(Paragraph(b, styles["BodyText"])) for b in bullets],
                                      bulletType="bullet", leftIndent=12))
            bullets.clear()

    for kind, text in blocks:
        if kind == "bullet":
            bullets.append(text)
            continue
        flush()
        if kind == "pagebreak":
            story.append(PageBreak())
        elif kind == "h1":
            story += [Paragraph(text, styles["Title"]), Spacer(1, 6)]
        elif kind == "h2":
            story += [Spacer(1, 6), Paragraph(text, styles["Heading2"])]
        else:
            story.append(Paragraph(text, styles["BodyText"]))
    flush()

    def footer(canvas, doc):
        canvas.setFont("Helvetica", 8)
        canvas.drawString(2 * cm, 1.2 * cm, f"NovaHarbor Bank | Public | Page {doc.page}")

    SimpleDocTemplate(str(path), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm,
                      bottomMargin=2 * cm, title=blocks[0][1], author="NovaHarbor Bank").build(
        story, onFirstPage=footer, onLaterPages=footer)


def to_docx(blocks, path: Path) -> None:
    from docx import Document
    from docx.enum.text import WD_BREAK

    doc = Document()
    doc.core_properties.author = "NovaHarbor Bank"
    for kind, text in blocks:
        if kind == "pagebreak":
            doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
        elif kind == "h1":
            doc.add_heading(text, level=0)
        elif kind == "h2":
            doc.add_heading(text, level=2)
        elif kind == "bullet":
            doc.add_paragraph(text, style="List Bullet")
        else:
            doc.add_paragraph(text)
    doc.save(str(path))


def to_txt(blocks, path: Path) -> None:
    lines = []
    for kind, text in blocks:
        if kind == "pagebreak":
            lines.append("\f")
        elif kind == "h1":
            lines += [text.upper(), "=" * len(text), ""]
        elif kind == "h2":
            lines += ["", text, "-" * len(text)]
        elif kind == "bullet":
            lines.append(f"  * {text}")
        else:
            lines.append(text)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    for src in sorted(SRC.glob("*.md")):
        output, blocks = parse(src.read_text(encoding="utf-8"))
        target = OUT / output
        target.parent.mkdir(parents=True, exist_ok=True)
        {".pdf": to_pdf, ".docx": to_docx, ".txt": to_txt}[target.suffix](blocks, target)
        print(f"generated {target.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
