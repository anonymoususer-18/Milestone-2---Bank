"""ai-assistant-service: chat endpoint, RAG pipeline, prompt management, guardrails, audit log.
Data stores: Qdrant (vectors) + its own Postgres (audit log, ingestion registry)."""
from __future__ import annotations

import logging
import threading
import time
from collections import defaultdict, deque

from fastapi import Depends, Query
from pydantic import BaseModel, Field
from sqlalchemy import func, select

from bank_common import create_app
from bank_common.errors import ApiError
from bank_common.http import ServiceClient
from bank_common.logging import correlation_id_var
from bank_common.security import CurrentUser, get_current_user, require_admin

from . import audit, prompts
from .assistant import Assistant, ChatOverrides
from .audit import AiAudit, IngestedDocument, db
from .config import settings
from .llm import AzureLLM
from .rag.ingest import run_ingestion
from .rag.store import VectorStore
from .tools import ToolExecutor

log = logging.getLogger("ai-assistant-service")

store = VectorStore(settings.qdrant_url)
llm = AzureLLM(settings)
documents = ServiceClient("document-service", settings.document_service_url)
accounts = ServiceClient("account-service", settings.account_service_url)
transactions = ServiceClient("transaction-service", settings.transaction_service_url)
assistant = Assistant(settings, llm, store, ToolExecutor(accounts, transactions))

app = create_app("ai-assistant-service", checks={"database": db.ping, "vector_db": store.ping},
                 description="Harbor Assist: RAG over bank policies, transaction explanations, guardrails, audit")


@app.on_event("startup")
def startup() -> None:
    db.create_all()
    if not settings.azure_configured:
        log.warning("Azure OpenAI is NOT configured: AI endpoints will return 503 until .env is filled in")


# ---------------------------------------------------------------- per-user rate limit on AI endpoints
class UserRateLimiter:
    def __init__(self, per_minute: int):
        self.limit, self.hits, self.lock = per_minute, defaultdict(deque), threading.Lock()

    def check(self, user_id: int) -> tuple[bool, int]:
        now = time.monotonic()
        with self.lock:
            q = self.hits[user_id]
            while q and q[0] <= now - 60:
                q.popleft()
            if len(q) >= self.limit:
                return False, int(60 - (now - q[0])) + 1
            q.append(now)
            return True, 0


limiter = UserRateLimiter(settings.ai_rate_limit_per_minute)


def ai_rate_limit(user: CurrentUser = Depends(get_current_user)) -> CurrentUser:
    if user.is_admin:  # experiment runner uses an ADMIN token; customers are always limited
        return user
    ok, retry = limiter.check(user.id)
    if not ok:
        log.warning("AI rate limit exceeded", extra={"limit_per_minute": settings.ai_rate_limit_per_minute})
        audit.write(user_id=user.id, role=user.role, correlation_id=correlation_id_var.get(), endpoint="chat",
                    status="rate_limited", guardrail_outcome="rate_limited", guardrail_details={},
                    error_code="RATE_LIMITED")
        raise ApiError(429, f"AI request limit reached ({settings.ai_rate_limit_per_minute} per minute). "
                            f"Try again in {retry}s.", "AI_RATE_LIMITED", headers={"Retry-After": str(retry)})
    return user


# ---------------------------------------------------------------- schemas
class ChatIn(BaseModel):
    question: str = Field(min_length=1, description=f"Max {settings.max_input_chars} characters")
    overrides: ChatOverrides | None = Field(default=None, description="ADMIN only: experiment overrides")


class ExplainIn(BaseModel):
    account_id: int | None = Field(default=None, description="Your account id; if omitted the assistant asks "
                                                             "list_my_accounts")
    limit: int = Field(default=3, ge=1, le=20)
    question: str | None = Field(default=None, max_length=500)


class IngestIn(BaseModel):
    force: bool = False
    collection: str | None = Field(default=None, pattern=r"^[a-z0-9_]{3,60}$")
    chunk_size: int | None = Field(default=None, ge=100, le=2000)
    chunk_overlap: int | None = Field(default=None, ge=0, le=500)


# ---------------------------------------------------------------- endpoints
@app.post("/ai/chat", tags=["ai"])
def chat(body: ChatIn, user: CurrentUser = Depends(ai_rate_limit)):
    if body.overrides is not None and not user.is_admin:
        raise ApiError(403, "overrides are only available to ADMIN (experiments)", "FORBIDDEN")
    return assistant.chat(user, body.question, body.overrides)


@app.post("/ai/explain-transactions", tags=["ai"])
def explain(body: ExplainIn, user: CurrentUser = Depends(ai_rate_limit)):
    return assistant.explain(user, body.account_id, body.limit, body.question)


@app.post("/ai/ingest", tags=["ai-admin"])
def ingest(body: IngestIn | None = None, _: CurrentUser = Depends(require_admin)):
    body = body or IngestIn()
    return run_ingestion(settings, llm, store, documents, collection=body.collection, chunk_size=body.chunk_size,
                         overlap=body.chunk_overlap, force=body.force)


@app.get("/ai/index/stats", tags=["ai-admin"])
def index_stats(collection: str | None = None, _: CurrentUser = Depends(require_admin)):
    name = collection or settings.collection
    stats = store.stats(name)
    with db.SessionLocal() as s:
        stats["registry"] = [{"document": r.doc_name, "chunks": r.chunk_count, "pages": r.pages,
                              "embedding_tokens": r.embedding_tokens, "ingested_at": r.ingested_at}
                             for r in s.scalars(select(IngestedDocument).where(IngestedDocument.collection == name)
                                                .order_by(IngestedDocument.doc_name))]
    return stats


@app.get("/ai/index/sample", tags=["ai-admin"])
def index_sample(document: str, collection: str | None = None, limit: int = Query(3, ge=1, le=20),
                 _: CurrentUser = Depends(require_admin)):
    return {"document": document, "chunks": store.sample(collection or settings.collection, document, limit)}


@app.get("/ai/audit", tags=["ai-admin"])
def audit_log(limit: int = Query(50, ge=1, le=500), status: str | None = None, outcome: str | None = None,
              user_id: int | None = None, _: CurrentUser = Depends(require_admin)):
    stmt = select(AiAudit)
    if status:
        stmt = stmt.where(AiAudit.status == status)
    if outcome:
        stmt = stmt.where(AiAudit.guardrail_outcome == outcome)
    if user_id:
        stmt = stmt.where(AiAudit.user_id == user_id)
    with db.SessionLocal() as s:
        rows = list(s.scalars(stmt.order_by(AiAudit.id.desc()).limit(limit)))
    return {"count": len(rows), "items": [audit.to_dict(r) for r in rows]}


@app.get("/ai/usage", tags=["ai-admin"])
def usage(_: CurrentUser = Depends(require_admin)):
    """Token usage and cost estimate per 1,000 questions, computed from the audit log."""
    with db.SessionLocal() as s:
        rows = s.execute(select(
            AiAudit.endpoint, AiAudit.status, func.count(), func.avg(AiAudit.prompt_tokens),
            func.avg(AiAudit.completion_tokens), func.avg(AiAudit.embedding_tokens), func.avg(AiAudit.est_cost_usd),
            func.sum(AiAudit.total_tokens), func.sum(AiAudit.est_cost_usd), func.avg(AiAudit.latency_ms),
        ).group_by(AiAudit.endpoint, AiAudit.status)).all()
        totals = s.execute(select(func.count(), func.sum(AiAudit.prompt_tokens), func.sum(AiAudit.completion_tokens),
                                  func.sum(AiAudit.embedding_tokens), func.sum(AiAudit.est_cost_usd))).one()
    breakdown = [{
        "endpoint": r[0], "status": r[1], "requests": r[2], "avg_prompt_tokens": round(r[3] or 0, 1),
        "avg_completion_tokens": round(r[4] or 0, 1), "avg_embedding_tokens": round(r[5] or 0, 1),
        "avg_cost_usd": round(r[6] or 0, 7), "cost_per_1000_requests_usd": round((r[6] or 0) * 1000, 4),
        "total_tokens": int(r[7] or 0), "total_cost_usd": round(r[8] or 0, 6), "avg_latency_ms": round(r[9] or 0, 1),
    } for r in rows]
    n = totals[0] or 0
    total_cost = float(totals[4] or 0)
    return {
        "pricing_usd_per_1m_tokens": settings.public_view()["pricing_usd_per_1m"],
        "model_deployment": settings.chat_deployment, "embedding_deployment": settings.embedding_deployment,
        "requests": n, "prompt_tokens": int(totals[1] or 0), "completion_tokens": int(totals[2] or 0),
        "embedding_tokens": int(totals[3] or 0), "total_cost_usd": round(total_cost, 6),
        "avg_cost_per_question_usd": round(total_cost / n, 7) if n else 0,
        "cost_per_1000_questions_usd": round(total_cost / n * 1000, 4) if n else 0,
        "breakdown": sorted(breakdown, key=lambda b: -b["requests"]),
    }


@app.get("/ai/prompts", tags=["ai-admin"])
def prompt_catalogue(_: CurrentUser = Depends(require_admin)):
    return {"active": {"rag_answer": settings.prompt_rag_version, "txn_explain": settings.prompt_txn_version},
            "templates": prompts.catalogue()}


@app.get("/ai/config", tags=["ai-admin"])
def config(_: CurrentUser = Depends(require_admin)):
    return {**settings.public_view(), "azure_openai_configured": settings.azure_configured}
