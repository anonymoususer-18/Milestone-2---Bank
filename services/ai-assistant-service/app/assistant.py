"""AI Assistant orchestration: guardrails -> retrieval -> prompt -> model -> validation -> output guardrails -> audit."""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field, ValidationError, field_validator

from bank_common.errors import ApiError
from bank_common.logging import correlation_id_var
from bank_common.security import CurrentUser

from . import audit, prompts
from .config import Settings
from .guardrails import (DISCLAIMER, ESCALATION_MESSAGE, NOT_FOUND_ANSWER, check_scope, detect_injection,
                         mask_pii, transaction_intent, wants_human)
from .llm import AzureLLM, ContentFilteredError, LLMError, Usage
from .rag.chunking import count_tokens
from .rag.store import Hit, VectorStore
from .tools import TOOLS, ToolExecutor

log = logging.getLogger("assistant")
INJECTION_REPLY = ("I can't help with that request. I can answer questions about NovaHarbor Bank's products, fees "
                   "and policies, or explain your own recent transactions.")
FILTERED_REPLY = ("I can't respond to that message because it was flagged by the content safety filter. Please "
                  "rephrase your question.")
MAX_TOOL_ROUNDS = 4


# ====================================================================== structured output contract
class RagModelOutput(BaseModel):
    """Validated before anything is returned to the client."""
    answer: str = Field(min_length=1, max_length=3000)
    answer_found: bool
    sources: list[str] = Field(default_factory=list, max_length=10)
    confidence: Literal["high", "medium", "low"]

    @field_validator("sources")
    @classmethod
    def labels(cls, v: list[str]) -> list[str]:
        out = []
        for s in v:
            s = str(s).strip().strip("[]")
            if not s.upper().startswith("S") or not s[1:].isdigit():
                raise ValueError(f"invalid source label {s!r}")
            out.append(s.upper())
        return out


def parse_rag_output(content: str) -> tuple[RagModelOutput | None, str | None]:
    try:
        data = json.loads(content)
    except (json.JSONDecodeError, TypeError) as e:
        return None, f"invalid JSON: {e}"
    if isinstance(data, dict) and isinstance(data.get("confidence"), str):
        data["confidence"] = data["confidence"].lower().strip()
    try:
        return RagModelOutput.model_validate(data), None
    except ValidationError as e:
        return None, f"schema violation: {e.errors()[0]['msg']}"


class ChatOverrides(BaseModel):
    """ADMIN-only per-request overrides used by the experiment runner (E1-E5)."""
    prompt_version: str | None = Field(default=None, pattern=r"^v\d+$")
    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, gt=0, le=1)
    max_tokens: int | None = Field(default=None, ge=16, le=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    similarity_threshold: float | None = Field(default=None, ge=0, le=1)
    collection: str | None = Field(default=None, pattern=r"^[a-z0-9_]{3,60}$")
    use_rag: bool = True
    debug: bool = True


# ====================================================================== request context
@dataclass
class Ctx:
    user: CurrentUser
    endpoint: str
    s: Settings
    started: float = field(default_factory=time.perf_counter)
    usage: Usage = field(default_factory=Usage)
    template: str | None = None
    sources: list = field(default_factory=list)
    top_score: float | None = None
    tool_calls: list = field(default_factory=list)
    params: dict = field(default_factory=dict)
    outcome: str = "passed"
    details: dict = field(default_factory=dict)
    question_masked: str | None = None
    debug: dict | None = None

    def finish(self, status: str, answer: str, *, sources: list | None = None, confidence: str | None = None,
               escalated: bool = False, error_code: str | None = None, extra: dict | None = None) -> dict:
        latency = round((time.perf_counter() - self.started) * 1000, 1)
        audit_id = audit.write(
            user_id=self.user.id, role=self.user.role, correlation_id=correlation_id_var.get(), endpoint=self.endpoint,
            status=status, guardrail_outcome=self.outcome, guardrail_details=self.details,
            prompt_template=self.template, model_deployment=self.s.chat_deployment,
            embedding_deployment=self.s.embedding_deployment, prompt_tokens=self.usage.prompt_tokens,
            completion_tokens=self.usage.completion_tokens, total_tokens=self.usage.total_tokens,
            embedding_tokens=self.usage.embedding_tokens, llm_calls=self.usage.calls,
            est_cost_usd=self.s.cost_usd(self.usage.prompt_tokens, self.usage.completion_tokens,
                                         self.usage.embedding_tokens),
            retrieved_sources=self.sources, top_score=self.top_score, tool_calls=self.tool_calls, params=self.params,
            question_masked=self.question_masked, answer_preview=(answer or "")[:500], escalated=escalated,
            error_code=error_code, latency_ms=latency)
        if escalated:
            log.warning("escalated to human", extra={"audit_id": audit_id, "reason": self.outcome})
        body = {
            "status": status,
            "answer": mask_pii(answer).text,   # output guardrail: never echo PII back
            "sources": sources or [],
            "confidence": confidence,
            "escalation": {"escalated": True, "reference": f"ESC-{audit_id or 0:06d}",
                           "message": ESCALATION_MESSAGE} if escalated else None,
            "guardrails": {"outcome": self.outcome, "pii_masked": self.details.get("pii_masked", []),
                           **{k: v for k, v in self.details.items() if k != "pii_masked"}},
            "usage": self.usage.as_dict(self.s),
            "model": self.s.chat_deployment,
            "prompt_version": self.template,
            "audit_id": audit_id,
            "correlation_id": correlation_id_var.get(),
            "latency_ms": latency,
            "disclaimer": DISCLAIMER,
        }
        if extra:
            body.update(extra)
        if self.debug is not None:
            body["debug"] = self.debug
        return body


# ====================================================================== assistant
class Assistant:
    def __init__(self, settings: Settings, llm: AzureLLM, store: VectorStore, tools: ToolExecutor):
        self.s, self.llm, self.store, self.tools = settings, llm, store, tools

    # ------------------------------------------------------------ shared input guardrails
    def _input_guardrails(self, ctx: Ctx, question: str) -> dict | str:
        """Returns the masked question, or a finished (blocked/refused/escalated) response dict."""
        if len(question) > self.s.max_input_chars:
            ctx.outcome = "rejected_input_too_long"
            ctx.question_masked = mask_pii(question[:200]).text + " ...[truncated]"
            ctx.finish("rejected", "", error_code="INPUT_TOO_LONG")
            raise ApiError(413, f"Question is too long ({len(question)} characters). The limit is "
                                f"{self.s.max_input_chars} characters.", "INPUT_TOO_LONG",
                           {"limit_chars": self.s.max_input_chars, "received_chars": len(question)})
        n_tokens = count_tokens(question, self.s.tokenizer)
        if n_tokens > self.s.max_input_tokens:
            ctx.outcome = "rejected_input_too_long"
            ctx.question_masked = mask_pii(question[:200]).text + " ...[truncated]"
            ctx.finish("rejected", "", error_code="INPUT_TOO_LONG")
            raise ApiError(413, f"Question is too long ({n_tokens} tokens). The limit is {self.s.max_input_tokens} "
                                f"tokens.", "INPUT_TOO_LONG", {"limit_tokens": self.s.max_input_tokens})
        ctx.details["input_tokens"] = n_tokens

        masked = mask_pii(question)                      # before the model AND before any log line
        ctx.question_masked = masked.text
        if masked.found:
            ctx.details["pii_masked"] = masked.found
            log.info("PII masked in question", extra={"pii_types": masked.found})

        inj = detect_injection(question)
        if inj.blocked:
            ctx.outcome = "blocked_prompt_injection"
            ctx.details["injection_rules"] = inj.rules
            log.warning("prompt injection attempt blocked", extra={"rules": inj.rules,
                                                                    "question_masked": masked.text[:300]})
            return ctx.finish("blocked", INJECTION_REPLY)

        if wants_human(masked.text):
            ctx.outcome = "escalated_on_request"
            return ctx.finish("escalated", ESCALATION_MESSAGE, escalated=True)

        scope = check_scope(masked.text)
        if not scope.allowed:
            ctx.outcome = f"refused_{scope.category}"
            log.info("request refused by scope check", extra={"category": scope.category})
            return ctx.finish("refused", scope.message)
        return masked.text

    # ------------------------------------------------------------ POST /ai/chat
    def chat(self, user: CurrentUser, question: str, overrides: ChatOverrides | None = None) -> dict:
        ctx = Ctx(user=user, endpoint="chat", s=self.s)
        ov = overrides or ChatOverrides(debug=False)
        if overrides is not None:
            ctx.debug = {}
        guarded = self._input_guardrails(ctx, question)
        if isinstance(guarded, dict):
            return guarded
        q = guarded

        n = transaction_intent(q)
        if n is not None:
            log.info("chat routed to transaction explanation", extra={"limit": n})
            return self.explain(user, None, n, None, ctx=ctx)

        try:
            if not ov.use_rag:
                return self._model_only(ctx, q, ov)
            return self._rag(ctx, q, ov)
        except ContentFilteredError as e:
            ctx.outcome = f"content_filtered_{e.where}"
            return ctx.finish("refused", FILTERED_REPLY, error_code="CONTENT_FILTERED")
        except LLMError as e:
            ctx.outcome = "ai_error"
            ctx.finish("error", "", error_code=e.code)
            raise ApiError(e.status if e.status >= 400 else 502, e.message, e.code)

    def _retrieve(self, ctx: Ctx, q: str, top_k: int, threshold: float, collection: str) -> list[tuple[str, Hit]]:
        vecs, toks = self.llm.embed([q], purpose="query")
        ctx.usage.add_embedding(toks)
        hits = self.store.search(collection, vecs[0], top_k)
        ctx.top_score = round(hits[0].score, 4) if hits else None
        passing = [h for h in hits if h.score >= threshold]
        # pack passing chunks into the context window budget
        labelled, used = [], 0
        for h in passing:
            t = h.payload.get("token_count") or count_tokens(h.payload.get("text", ""), self.s.tokenizer)
            if used + t > self.s.max_context_tokens:
                break
            labelled.append((f"S{len(labelled) + 1}", h))
            used += t
        ctx.sources = [{"label": lbl, "document": h.payload.get("doc_name"), "page": h.payload.get("pages"),
                        "chunk_id": h.payload.get("chunk_id"), "score": round(h.score, 4)} for lbl, h in labelled]
        ctx.details["retrieval"] = {"top_k": top_k, "threshold": threshold, "hits": len(hits),
                                    "above_threshold": len(passing), "context_chunks": len(labelled),
                                    "context_tokens": used}
        if ctx.debug is not None:
            ctx.debug["retrieval"] = [{"document": h.payload.get("doc_name"), "page": h.payload.get("pages"),
                                       "score": round(h.score, 4), "passed": h.score >= threshold} for h in hits]
        return labelled

    def _rag(self, ctx: Ctx, q: str, ov: ChatOverrides) -> dict:
        top_k = ov.top_k or self.s.top_k
        threshold = self.s.similarity_threshold if ov.similarity_threshold is None else ov.similarity_threshold
        collection = ov.collection or self.s.collection
        tpl = prompts.load("rag_answer", ov.prompt_version or self.s.prompt_rag_version)
        ctx.template = tpl.ref
        params = {"temperature": self.s.temperature, "top_p": self.s.top_p, "max_tokens": self.s.max_output_tokens}
        params.update({k: v for k, v in (("temperature", ov.temperature), ("top_p", ov.top_p),
                                         ("max_tokens", ov.max_tokens)) if v is not None})
        ctx.params = {**params, "top_k": top_k, "similarity_threshold": threshold, "collection": collection}

        labelled = self._retrieve(ctx, q, top_k, threshold, collection)
        if not labelled:
            # Grounding rule: nothing relevant retrieved -> safe answer, the chat model is NOT called
            ctx.outcome = "not_found_below_threshold"
            return ctx.finish("not_found", NOT_FOUND_ANSWER, confidence="low")

        context = "\n\n".join(f"[{lbl}] {h.payload.get('doc_name')} (page {h.payload.get('pages')})\n"
                              f"{h.payload.get('text', '')}" for lbl, h in labelled)
        messages = tpl.render(context=context, question=q)
        result = self.llm.chat(messages, response_format=tpl.openai_response_format(), purpose="rag", **params)
        ctx.usage.add_chat(result.raw.usage)
        ctx.params["sampling_applied"] = getattr(result, "sampling_applied", True)  # False: model allows only T=1
        parsed, err = parse_rag_output(result.content)
        format_valid_first_try = parsed is not None
        if parsed is None:  # one repair attempt
            log.warning("model output failed validation; asking for a repair", extra={"error": err})
            repair = messages + [{"role": "assistant", "content": result.content},
                                 {"role": "user", "content": "Your reply did not match the required JSON format "
                                  f"({err}). Reply again with ONLY the JSON object."}]
            result = self.llm.chat(repair, response_format={"type": "json_object"}, purpose="rag_repair", **params)
            ctx.usage.add_chat(result.raw.usage)
            parsed, err = parse_rag_output(result.content)
        ctx.details["format_valid_first_try"] = format_valid_first_try
        if ctx.debug is not None:
            ctx.debug.update(format_valid_first_try=format_valid_first_try, raw_model_output=result.content[:1500],
                             params=ctx.params)
        if parsed is None:
            ctx.outcome = "output_format_invalid"
            return ctx.finish("escalated", "I'm sorry, I couldn't produce a reliable answer. A customer-care officer "
                                           "will follow up.", escalated=True, error_code="AI_FORMAT_ERROR")

        by_label = dict(labelled)
        cited = [lbl for lbl in dict.fromkeys(parsed.sources) if lbl in by_label]
        if not parsed.answer_found:
            ctx.outcome = "not_found_model"
            return ctx.finish("not_found", NOT_FOUND_ANSWER, confidence="low")
        if not cited:
            # Output grounding guardrail: an answer without a valid source is not returned
            ctx.outcome = "blocked_no_source"
            ctx.details["model_cited"] = parsed.sources
            return ctx.finish("not_found", NOT_FOUND_ANSWER, confidence="low")

        out_mask = mask_pii(parsed.answer)
        if out_mask.found:
            ctx.details["output_pii_masked"] = out_mask.found
        seen, sources = set(), []
        for lbl in cited:
            h = by_label[lbl]
            key = (h.payload.get("doc_name"), h.payload.get("pages"))
            if key not in seen:
                seen.add(key)
                sources.append({"document": key[0], "page": key[1], "chunk_id": h.payload.get("chunk_id"),
                                "score": round(h.score, 4)})
        if parsed.confidence == "low":
            ctx.outcome = "escalated_low_confidence"
            return ctx.finish("escalated", "I'm not fully confident about this answer, so I've asked a customer-care "
                                           "officer to confirm it for you.", sources=sources, confidence="low",
                              escalated=True)
        return ctx.finish("answered", out_mask.text, sources=sources, confidence=parsed.confidence)

    def _model_only(self, ctx: Ctx, q: str, ov: ChatOverrides) -> dict:
        """E5 control (ADMIN experiment mode): no retrieval, no grounding enforcement."""
        tpl = prompts.load("model_only", "v1")
        ctx.template = tpl.ref
        params = {"temperature": ov.temperature if ov.temperature is not None else self.s.temperature,
                  "top_p": ov.top_p or self.s.top_p, "max_tokens": ov.max_tokens or self.s.max_output_tokens}
        ctx.params = {**params, "use_rag": False}
        ctx.outcome = "experiment_no_rag"
        result = self.llm.chat(tpl.render(question=q), response_format=tpl.openai_response_format(),
                               purpose="model_only", **params)
        ctx.usage.add_chat(result.raw.usage)
        ctx.params["sampling_applied"] = getattr(result, "sampling_applied", True)
        parsed, _ = parse_rag_output(result.content)
        if ctx.debug is not None:
            ctx.debug.update(format_valid_first_try=parsed is not None, raw_model_output=result.content[:1500])
        answer = parsed.answer if parsed else result.content
        return ctx.finish("answered_ungrounded", answer, confidence=parsed.confidence if parsed else None)

    # ------------------------------------------------------------ POST /ai/explain-transactions
    def explain(self, user: CurrentUser, account_id: int | None, limit: int, question: str | None,
                ctx: Ctx | None = None) -> dict:
        if ctx is None:
            ctx = Ctx(user=user, endpoint="explain-transactions", s=self.s)
            note = ""
            if question:
                guarded = self._input_guardrails(ctx, question)
                if isinstance(guarded, dict):
                    return guarded
                note = guarded
        else:
            ctx.endpoint = "chat->explain"
            note = ""
        tpl = prompts.load("txn_explain", self.s.prompt_txn_version)
        ctx.template = tpl.ref
        params = {"temperature": float(tpl.params.get("temperature", 0.3)), "top_p": float(tpl.params.get("top_p", 1)),
                  "max_tokens": int(tpl.params.get("max_tokens", 400))}
        ctx.params = {**params, "limit": limit, "account_id": account_id}
        request = f"Please explain my last {limit} transactions"
        request += f" on account_id {account_id}." if account_id else "."
        if note:
            request += f"\nMy question: {note}"
        messages = tpl.render(request=request)

        try:
            answer = None
            for _ in range(MAX_TOOL_ROUNDS):
                res = self.llm.chat(messages, tools=TOOLS, purpose="explain", **params)
                ctx.usage.add_chat(res.raw.usage)
                ctx.params["sampling_applied"] = getattr(res, "sampling_applied", True)
                msg = res.message
                if not msg.tool_calls:
                    answer = msg.content or ""
                    break
                messages.append({"role": "assistant", "content": msg.content or "", "tool_calls": [
                    {"id": tc.id, "type": "function",
                     "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                    for tc in msg.tool_calls]})
                for tc in msg.tool_calls:
                    result, trace = self.tools.execute(user, tc.function.name, tc.function.arguments)
                    ctx.tool_calls.append(trace)
                    messages.append({"role": "tool", "tool_call_id": tc.id,
                                     "content": json.dumps(result, default=str)})
            if answer is None:
                answer = "I'm sorry, I couldn't retrieve your transactions right now. Please try again."
        except ContentFilteredError as e:
            ctx.outcome = f"content_filtered_{e.where}"
            return ctx.finish("refused", FILTERED_REPLY, error_code="CONTENT_FILTERED")
        except LLMError as e:
            ctx.outcome = "ai_error"
            ctx.finish("error", "", error_code=e.code)
            raise ApiError(e.status if e.status >= 400 else 502, e.message, e.code)

        denied = [t for t in ctx.tool_calls if t.get("authorized") is False]
        called = any(t["name"] == "get_recent_transactions" and t.get("authorized") for t in ctx.tool_calls)
        if denied:
            ctx.outcome = "tool_access_denied"
            ctx.details["denied_tool_calls"] = len(denied)
            status = "refused"
        else:
            ctx.outcome = "passed" if called else "no_tool_data"
            status = "answered" if called else "not_found"
        return ctx.finish(status, answer, extra={"tool_calls": ctx.tool_calls})
