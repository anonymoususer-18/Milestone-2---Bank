"""Ingestion pipeline: Azure Blob (via document-service) -> extract -> chunk -> embed (Azure OpenAI) -> Qdrant.

Re-ingestion without duplicates
-------------------------------
* Each blob gets a fingerprint = sha256(etag/md5 + chunk settings + embedding deployment).
* Unchanged fingerprint -> skipped (no embedding cost).
* Changed blob -> its old points are deleted, new points upserted with deterministic IDs.
* Blob removed from storage -> its points and registry row are deleted.
"""
from __future__ import annotations

import hashlib
import logging
import threading
import time
from datetime import datetime, timezone

from sqlalchemy import select

from bank_common.errors import ApiError
from bank_common.http import ServiceClient

from ..audit import IngestedDocument, db
from ..config import Settings
from ..llm import AzureLLM
from .chunking import chunk_pages
from .extract import extract
from .store import VectorStore, point_id

log = logging.getLogger("ingestion")
_lock = threading.Lock()
EMBED_BATCH = 16


def fingerprint(doc: dict, chunk_size: int, overlap: int, embedding_deployment: str) -> str:
    # content hash when available: re-uploading identical bytes is NOT a change (no re-embedding cost)
    content = doc.get("content_md5") or f"{doc.get('etag')}|{doc.get('last_modified')}"
    basis = f"{content}|{chunk_size}|{overlap}|{embedding_deployment}"
    return hashlib.sha256(basis.encode()).hexdigest()


def run_ingestion(settings: Settings, llm: AzureLLM, store: VectorStore, documents: ServiceClient, *,
                  collection: str | None = None, chunk_size: int | None = None, overlap: int | None = None,
                  force: bool = False) -> dict:
    collection = collection or settings.collection
    chunk_size = chunk_size or settings.chunk_size
    overlap = settings.chunk_overlap if overlap is None else overlap
    if not _lock.acquire(blocking=False):
        raise ApiError(409, "An ingestion run is already in progress", "INGESTION_RUNNING")
    started = time.perf_counter()
    try:
        listing = documents.get("/internal/documents", internal=True).json()
        blobs = {d["name"]: d for d in listing["documents"]}
        log.info("ingestion started", extra={"collection": collection, "blobs": len(blobs), "chunk_size": chunk_size,
                                             "overlap": overlap, "force": force})
        results, total_embed_tokens = [], 0

        with db.SessionLocal() as s:
            registry = {r.doc_name: r for r in s.scalars(
                select(IngestedDocument).where(IngestedDocument.collection == collection))}

            # 1) blobs deleted from storage -> remove their chunks
            for name in sorted(set(registry) - set(blobs)):
                store.delete_document(collection, name)
                s.delete(registry[name])
                s.commit()
                results.append({"document": name, "status": "deleted"})
                log.info("document removed from index", extra={"doc_name": name})

            # 2) new or changed blobs
            for name, doc in sorted(blobs.items()):
                fp = fingerprint(doc, chunk_size, overlap, settings.embedding_deployment)
                reg = registry.get(name)
                if reg and reg.fingerprint == fp and not force and store.count(collection, name) == reg.chunk_count:
                    results.append({"document": name, "status": "unchanged", "chunks": reg.chunk_count})
                    log.info("document unchanged, skipped", extra={"doc_name": name})
                    continue
                try:
                    data = documents.get(f"/internal/documents/{name}/content", internal=True).content
                    pages = extract(name, data)
                    chunks = chunk_pages(pages, chunk_size, overlap, settings.tokenizer)
                    if not chunks:
                        results.append({"document": name, "status": "empty"})
                        continue
                    vectors, embed_tokens = [], 0
                    for i in range(0, len(chunks), EMBED_BATCH):
                        batch = chunks[i:i + EMBED_BATCH]
                        # a small contextual header improves retrieval for short chunks
                        texts = [f"Document: {name}\n{c.text}" for c in batch]
                        vecs, toks = llm.embed(texts, purpose="ingest")
                        vectors += vecs
                        embed_tokens += toks
                    store.ensure_collection(collection, len(vectors[0]))
                    store.delete_document(collection, name)  # replace, never duplicate
                    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
                    ids = [point_id(collection, name, c.index) for c in chunks]
                    payloads = [{
                        "doc_name": name, "blob_path": doc.get("blob_path", name), "page": c.page_start,
                        "page_start": c.page_start, "page_end": c.page_end, "pages": c.pages_label,
                        "chunk_id": f"{name}#{c.index}", "chunk_index": c.index, "token_count": c.token_count,
                        "upload_date": doc.get("uploaded_at") or doc.get("last_modified"),
                        "last_modified": doc.get("last_modified"), "etag": doc.get("etag"),
                        "chunk_size": chunk_size, "chunk_overlap": overlap, "ingested_at": now, "text": c.text,
                    } for c in chunks]
                    store.upsert(collection, ids, vectors, payloads)
                    if reg is None:
                        reg = IngestedDocument(collection=collection, doc_name=name)
                        s.add(reg)
                    reg.fingerprint, reg.etag, reg.chunk_count = fp, doc.get("etag"), len(chunks)
                    reg.pages, reg.embedding_tokens = len(pages), embed_tokens
                    s.commit()
                    total_embed_tokens += embed_tokens
                    status = "reindexed" if name in registry else "ingested"
                    results.append({"document": name, "status": status, "pages": len(pages), "chunks": len(chunks),
                                    "embedding_tokens": embed_tokens})
                    log.info("document ingested", extra={"doc_name": name, "status": status, "pages": len(pages),
                                                         "chunks": len(chunks), "embedding_tokens": embed_tokens})
                except ApiError:
                    raise
                except Exception as exc:
                    s.rollback()
                    log.exception("failed to ingest %s", name)
                    results.append({"document": name, "status": "failed", "error": str(exc)[:200]})

        summary = {
            "collection": collection, "chunk_size_tokens": chunk_size, "chunk_overlap_tokens": overlap,
            "documents_in_blob": len(blobs), "results": results,
            "total_points_in_collection": store.count(collection),
            "embedding_tokens": total_embed_tokens,
            "estimated_cost_usd": settings.cost_usd(0, 0, total_embed_tokens),
            "duration_ms": round((time.perf_counter() - started) * 1000, 1),
        }
        log.info("ingestion finished", extra={k: v for k, v in summary.items() if k != "results"})
        return summary
    finally:
        _lock.release()
