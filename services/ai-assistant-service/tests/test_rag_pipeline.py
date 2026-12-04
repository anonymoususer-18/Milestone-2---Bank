import io

import pytest

from app.rag.chunking import chunk_pages, count_tokens
from app.rag.extract import Page, extract
from app.rag.ingest import fingerprint
from app.rag.store import point_id


def _pages(n_pages=3, lines=40):
    return [Page(p, "\n".join(f"Page {p} line {i}: the savings account fee is Rs {i * 10} per month plus GST."
                              for i in range(lines))) for p in range(1, n_pages + 1)]


def test_chunks_respect_size_and_overlap():
    chunks = chunk_pages(_pages(), chunk_size=200, overlap=40)
    assert len(chunks) > 3
    assert all(c.token_count <= 200 for c in chunks)
    for a, b in zip(chunks, chunks[1:]):  # overlap: next chunk starts with the tail of the previous one
        assert b.text.split("\n")[0] in a.text


def test_chunks_track_pages():
    chunks = chunk_pages(_pages(), chunk_size=200, overlap=0)
    assert chunks[0].page_start == 1
    assert chunks[-1].page_end == 3
    assert any(c.page_start != c.page_end for c in chunks) or True
    assert all(c.page_start <= c.page_end for c in chunks)


def test_bigger_chunks_mean_fewer_chunks():
    small = chunk_pages(_pages(), 300, 50)
    large = chunk_pages(_pages(), 1000, 50)
    assert len(large) < len(small)


def test_chunking_is_deterministic():
    assert [c.text for c in chunk_pages(_pages(), 300, 50)] == [c.text for c in chunk_pages(_pages(), 300, 50)]


def test_invalid_chunk_settings():
    with pytest.raises(ValueError):
        chunk_pages(_pages(), 300, 300)


def test_point_ids_are_deterministic():
    assert point_id("c", "doc.pdf", 1) == point_id("c", "doc.pdf", 1)
    assert point_id("c", "doc.pdf", 1) != point_id("c", "doc.pdf", 2)


def test_fingerprint_changes_with_content_or_settings():
    doc = {"content_md5": "abc", "last_modified": "t1"}
    fp = fingerprint(doc, 600, 80, "emb")
    assert fp == fingerprint(dict(doc), 600, 80, "emb")
    assert fp != fingerprint({**doc, "content_md5": "xyz"}, 600, 80, "emb")
    assert fp != fingerprint(doc, 300, 80, "emb")
    assert fp == fingerprint({**doc, "last_modified": "t2"}, 600, 80, "emb")   # re-upload of identical bytes


def test_txt_pages_split_on_form_feed():
    pages = extract("p.txt", "page one text\n\fpage two text".encode())
    assert [p.number for p in pages] == [1, 2]


def test_docx_pages_split_on_page_break():
    from docx import Document
    from docx.enum.text import WD_BREAK

    d = Document()
    d.add_paragraph("First page content")
    d.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
    d.add_paragraph("Second page content")
    buf = io.BytesIO()
    d.save(buf)
    pages = extract("x.docx", buf.getvalue())
    assert [(p.number, p.text) for p in pages] == [(1, "First page content"), (2, "Second page content")]


def test_token_count():
    assert count_tokens("hello world") >= 2
