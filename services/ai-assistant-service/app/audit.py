"""Audit store (ai-assistant-service's own Postgres DB): one row per AI request + the ingestion registry.

The audit log never stores unmasked PII: question and answer are masked again right before writing.
"""
from __future__ import annotations

import logging
from datetime import datetime

from sqlalchemy import JSON, Boolean, DateTime, Float, Integer, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column

from bank_common.db import Base, Database

from .guardrails import mask_pii

log = logging.getLogger("audit")
db = Database()


class AiAudit(Base):
    __tablename__ = "ai_audit"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), index=True)
    user_id: Mapped[int | None] = mapped_column(Integer, index=True, nullable=True)
    role: Mapped[str | None] = mapped_column(String(20), nullable=True)
    correlation_id: Mapped[str] = mapped_column(String(64), index=True)
    endpoint: Mapped[str] = mapped_column(String(40))
    status: Mapped[str] = mapped_column(String(30), index=True)
    guardrail_outcome: Mapped[str] = mapped_column(String(40), index=True)
    guardrail_details: Mapped[dict] = mapped_column(JSON, default=dict)
    prompt_template: Mapped[str | None] = mapped_column(String(40), nullable=True)
    model_deployment: Mapped[str | None] = mapped_column(String(80), nullable=True)
    embedding_deployment: Mapped[str | None] = mapped_column(String(80), nullable=True)
    prompt_tokens: Mapped[int] = mapped_column(Integer, default=0)
    completion_tokens: Mapped[int] = mapped_column(Integer, default=0)
    total_tokens: Mapped[int] = mapped_column(Integer, default=0)
    embedding_tokens: Mapped[int] = mapped_column(Integer, default=0)
    llm_calls: Mapped[int] = mapped_column(Integer, default=0)
    est_cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    retrieved_sources: Mapped[list] = mapped_column(JSON, default=list)
    top_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    tool_calls: Mapped[list] = mapped_column(JSON, default=list)
    params: Mapped[dict] = mapped_column(JSON, default=dict)
    question_masked: Mapped[str | None] = mapped_column(Text, nullable=True)
    answer_preview: Mapped[str | None] = mapped_column(Text, nullable=True)
    escalated: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    error_code: Mapped[str | None] = mapped_column(String(40), nullable=True)
    latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)


class IngestedDocument(Base):
    """Registry used for idempotent re-ingestion (one row per collection + blob)."""
    __tablename__ = "ingested_documents"
    collection: Mapped[str] = mapped_column(String(80), primary_key=True)
    doc_name: Mapped[str] = mapped_column(String(200), primary_key=True)
    fingerprint: Mapped[str] = mapped_column(String(64))
    etag: Mapped[str | None] = mapped_column(String(80), nullable=True)
    chunk_count: Mapped[int] = mapped_column(Integer)
    pages: Mapped[int] = mapped_column(Integer, default=0)
    embedding_tokens: Mapped[int] = mapped_column(Integer, default=0)
    ingested_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(),
                                                  onupdate=func.now())


def write(**fields) -> int | None:
    """Best effort: an audit failure is logged loudly but does not break the user's request."""
    for key in ("question_masked", "answer_preview"):
        if fields.get(key):
            fields[key] = mask_pii(fields[key]).text[:2000]  # defence in depth: never persist raw PII
    try:
        with db.SessionLocal() as s:
            row = AiAudit(**fields)
            s.add(row)
            s.commit()
            log.info("audit written", extra={"audit_id": row.id, "status": fields.get("status"),
                                             "guardrail_outcome": fields.get("guardrail_outcome"),
                                             "total_tokens": fields.get("total_tokens", 0)})
            return row.id
    except Exception:
        log.exception("AUDIT WRITE FAILED")
        return None


def to_dict(r: AiAudit) -> dict:
    return {c.name: getattr(r, c.name) for c in AiAudit.__table__.columns}
