"""Qdrant vector store (runs locally in its own container). Cosine similarity."""
from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass

from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

log = logging.getLogger("vector-store")
POINT_NAMESPACE = uuid.UUID("6f1c1a52-3a0e-4c56-9d2b-6b1f6a0e2f11")


def point_id(collection: str, doc_name: str, chunk_index: int) -> str:
    """Deterministic ID: re-ingesting the same chunk overwrites it instead of duplicating it."""
    return str(uuid.uuid5(POINT_NAMESPACE, f"{collection}:{doc_name}:{chunk_index}"))


@dataclass
class Hit:
    score: float
    payload: dict


class VectorStore:
    def __init__(self, url: str):
        self.client = QdrantClient(url=url, timeout=10)

    def ping(self) -> bool:
        try:
            self.client.get_collections()
            return True
        except Exception:
            return False

    def ensure_collection(self, name: str, dim: int) -> None:
        if self.client.collection_exists(name):
            return
        self.client.create_collection(name, vectors_config=qm.VectorParams(size=dim, distance=qm.Distance.COSINE))
        self.client.create_payload_index(name, "doc_name", qm.PayloadSchemaType.KEYWORD)
        log.info("created collection %s (dim=%s, cosine)", name, dim)

    def exists(self, name: str) -> bool:
        return self.client.collection_exists(name)

    def delete_document(self, name: str, doc_name: str) -> None:
        if not self.client.collection_exists(name):
            return
        self.client.delete(name, points_selector=qm.FilterSelector(filter=qm.Filter(
            must=[qm.FieldCondition(key="doc_name", match=qm.MatchValue(value=doc_name))])), wait=True)

    def upsert(self, name: str, ids: list[str], vectors: list[list[float]], payloads: list[dict]) -> None:
        self.client.upsert(name, points=qm.Batch(ids=ids, vectors=vectors, payloads=payloads), wait=True)

    def search(self, name: str, vector: list[float], top_k: int) -> list[Hit]:
        if not self.client.collection_exists(name):
            return []
        res = self.client.query_points(name, query=vector, limit=top_k, with_payload=True)
        return [Hit(score=p.score, payload=p.payload or {}) for p in res.points]

    def count(self, name: str, doc_name: str | None = None) -> int:
        if not self.client.collection_exists(name):
            return 0
        flt = None
        if doc_name:
            flt = qm.Filter(must=[qm.FieldCondition(key="doc_name", match=qm.MatchValue(value=doc_name))])
        return self.client.count(name, count_filter=flt, exact=True).count

    def stats(self, name: str) -> dict:
        if not self.client.collection_exists(name):
            return {"collection": name, "exists": False, "points": 0, "documents": {}}
        info = self.client.get_collection(name)
        docs: dict[str, int] = {}
        offset = None
        while True:
            points, offset = self.client.scroll(name, limit=256, offset=offset, with_payload=["doc_name"],
                                                with_vectors=False)
            for p in points:
                d = (p.payload or {}).get("doc_name", "?")
                docs[d] = docs.get(d, 0) + 1
            if offset is None:
                break
        vec = info.config.params.vectors
        return {"collection": name, "exists": True, "points": info.points_count, "status": str(info.status),
                "vector_size": getattr(vec, "size", None), "distance": str(getattr(vec, "distance", "")),
                "documents": dict(sorted(docs.items()))}

    def sample(self, name: str, doc_name: str, limit: int = 3) -> list[dict]:
        if not self.client.collection_exists(name):
            return []
        points, _ = self.client.scroll(name, limit=limit, with_payload=True, with_vectors=False, scroll_filter=qm.Filter(
            must=[qm.FieldCondition(key="doc_name", match=qm.MatchValue(value=doc_name))]))
        return [{"id": str(p.id), **{k: v for k, v in (p.payload or {}).items() if k != "text"},
                 "text_preview": (p.payload or {}).get("text", "")[:200]} for p in points]
