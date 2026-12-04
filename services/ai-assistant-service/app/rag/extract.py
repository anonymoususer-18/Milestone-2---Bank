"""Text extraction with page numbers, so citations can say "document, page N".

* PDF  -> one entry per physical page (pypdf)
* DOCX -> pages split on explicit page breaks (w:br type="page" / page-break-before)
* TXT  -> pages split on form-feed characters (\f)
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass


@dataclass
class Page:
    number: int
    text: str


_FOOTER_RX = re.compile(r"^NovaHarbor Bank \| Public \| Page \d+\s*$", re.M)


def _clean(text: str) -> str:
    text = _FOOTER_RX.sub("", text or "")
    text = text.replace(" ", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pdf(data: bytes) -> list[Page]:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    return [Page(i + 1, _clean(p.extract_text() or "")) for i, p in enumerate(reader.pages)]


def extract_docx(data: bytes) -> list[Page]:
    from docx import Document
    from docx.oxml.ns import qn

    doc = Document(io.BytesIO(data))
    pages: list[list[str]] = [[]]
    for para in doc.paragraphs:
        ppr = para._p.pPr
        if ppr is not None and ppr.find(qn("w:pageBreakBefore")) is not None and pages[-1]:
            pages.append([])
        text = para.text.strip()
        if text:
            style = (para.style.name or "").lower() if para.style is not None else ""
            pages[-1].append(f"- {text}" if "list" in style else text)
        for br in para._p.iter(qn("w:br")):
            if br.get(qn("w:type")) == "page":
                pages.append([])
                break
    for table in doc.tables:  # tables appended to the last page
        for row in table.rows:
            pages[-1].append(" | ".join(c.text.strip() for c in row.cells))
    out = [Page(i + 1, _clean("\n".join(lines))) for i, lines in enumerate(pages)]
    return [p for p in out if p.text] or [Page(1, "")]


def extract_txt(data: bytes) -> list[Page]:
    text = data.decode("utf-8", errors="replace")
    return [Page(i + 1, _clean(part)) for i, part in enumerate(text.split("\f")) if part.strip()]


def extract(name: str, data: bytes) -> list[Page]:
    ext = name.lower().rsplit(".", 1)[-1]
    if ext == "pdf":
        pages = extract_pdf(data)
    elif ext == "docx":
        pages = extract_docx(data)
    elif ext == "txt":
        pages = extract_txt(data)
    else:
        raise ValueError(f"unsupported document type: {name}")
    return [p for p in pages if p.text]
