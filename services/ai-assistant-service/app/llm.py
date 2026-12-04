"""Azure OpenAI client wrapper: chat + embeddings with retry/back-off, content-filter handling and token logging.

Error policy
------------
* 429 RateLimitError       -> retry, honouring Retry-After / retry-after-ms, else exponential back-off + jitter
* timeout / connection     -> retry with back-off
* 5xx InternalServerError  -> retry with back-off
* 400 with code content_filter (prompt filtered)        -> ContentFilteredError (no retry)
* finish_reason == "content_filter" (completion filtered) -> ContentFilteredError
* retries exhausted        -> LLMUnavailableError (API returns 503 AI_UNAVAILABLE)
"""
from __future__ import annotations

import logging
import os
import random
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import openai
from openai import AzureOpenAI

from .config import Settings

log = logging.getLogger("llm")


class LLMError(Exception):
    status = 502
    code = "AI_ERROR"

    def __init__(self, message: str, code: str | None = None):
        super().__init__(message)
        self.message = message
        if code:
            self.code = code


class ContentFilteredError(LLMError):
    status = 200
    code = "CONTENT_FILTERED"

    def __init__(self, where: str, detail: Any = None):
        super().__init__(f"Azure OpenAI content filter triggered on the {where}")
        self.where = where
        self.detail = detail


class UnsupportedParamError(LLMError):
    """The deployed model rejects a sampling parameter (e.g. reasoning-style models allow only temperature=1)."""
    code = "AI_UNSUPPORTED_PARAM"

    def __init__(self, param: str):
        super().__init__(f"model does not support parameter {param!r}")
        self.param = param


class LLMUnavailableError(LLMError):
    status = 503
    code = "AI_UNAVAILABLE"


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    embedding_tokens: int = 0
    calls: int = 0

    def add_chat(self, u) -> None:
        if u is None:
            return
        self.prompt_tokens += u.prompt_tokens or 0
        self.completion_tokens += u.completion_tokens or 0
        self.total_tokens += u.total_tokens or 0
        self.calls += 1

    def add_embedding(self, tokens: int) -> None:
        self.embedding_tokens += tokens
        self.calls += 1

    def as_dict(self, settings: Settings) -> dict:
        return {"prompt_tokens": self.prompt_tokens, "completion_tokens": self.completion_tokens,
                "total_tokens": self.total_tokens, "embedding_tokens": self.embedding_tokens,
                "llm_calls": self.calls,
                "estimated_cost_usd": settings.cost_usd(self.prompt_tokens, self.completion_tokens,
                                                        self.embedding_tokens)}


@dataclass
class ChatResult:
    message: Any
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float
    raw: Any = field(repr=False, default=None)
    sampling_applied: bool = True
    reasoning_tokens: int = 0

    @property
    def content(self) -> str:
        return self.message.content or ""


def _is_content_filter(exc: openai.BadRequestError) -> bool:
    if getattr(exc, "code", None) == "content_filter":
        return True
    body = getattr(exc, "body", None)
    text = str(body) if body is not None else str(exc)
    return "content_filter" in text or "ResponsibleAIPolicyViolation" in text


def _retry_after_seconds(exc: Exception) -> float | None:
    resp = getattr(exc, "response", None)
    if resp is None:
        return None
    headers = resp.headers
    try:
        if headers.get("retry-after-ms"):
            return float(headers["retry-after-ms"]) / 1000
        if headers.get("retry-after"):
            return float(headers["retry-after"])
    except ValueError:
        return None
    return None


class AzureLLM:
    def __init__(self, settings: Settings, client: Any = None, sleep: Callable[[float], None] = time.sleep):
        self.s = settings
        self._sleep = sleep
        self._client = client
        self._embed_client = client
        # "auto": send temperature/top_p; if the model rejects them, fall back to model defaults and remember it
        mode = os.getenv("LLM_SAMPLING_PARAMS", "auto").lower()
        self.sampling_supported: bool | None = {"on": True, "off": False}.get(mode)
        self.token_param = os.getenv("LLM_TOKEN_PARAM", "max_completion_tokens")

    @property
    def client(self):
        if self._client is None:
            if not self.s.chat_configured:
                raise LLMUnavailableError("Azure OpenAI chat deployment is not configured (see .env)",
                                          "AI_NOT_CONFIGURED")
            # max_retries=0: we own the retry policy so it is explicit, logged and testable
            self._client = AzureOpenAI(azure_endpoint=self.s.endpoint, api_key=self.s.api_key,
                                       api_version=self.s.api_version, timeout=self.s.llm_timeout, max_retries=0)
        return self._client

    @property
    def embed_client(self):
        """Same client unless AZURE_OPENAI_EMBEDDING_ENDPOINT points at a second Azure OpenAI resource."""
        if self._embed_client is None:
            if not self.s.embedding_configured:
                raise LLMUnavailableError("Azure OpenAI embedding deployment is not configured (see .env)",
                                          "AI_EMBEDDING_NOT_CONFIGURED")
            if self.s.embed_endpoint == self.s.endpoint and self.s.embed_api_key == self.s.api_key:
                self._embed_client = self.client
            else:
                self._embed_client = AzureOpenAI(azure_endpoint=self.s.embed_endpoint, api_key=self.s.embed_api_key,
                                                 api_version=self.s.api_version, timeout=self.s.llm_timeout,
                                                 max_retries=0)
        return self._embed_client

    # ------------------------------------------------------------ retry core
    def _with_retry(self, op: str, fn: Callable[[], Any]) -> Any:
        attempts = self.s.llm_max_retries + 1
        last: Exception | None = None
        for attempt in range(1, attempts + 1):
            try:
                return fn()
            except openai.BadRequestError as e:
                if _is_content_filter(e):
                    log.warning("content filter triggered on prompt", extra={"op": op})
                    raise ContentFilteredError("prompt", getattr(e, "body", None))
                param = getattr(e, "param", None) or ""
                if param in ("temperature", "top_p") and "support" in str(e).lower():
                    raise UnsupportedParamError(param)
                log.error("bad request to Azure OpenAI: %s", e, extra={"op": op})
                raise LLMError("The AI service rejected the request", "AI_BAD_REQUEST")
            except (openai.AuthenticationError, openai.PermissionDeniedError, openai.NotFoundError) as e:
                log.error("Azure OpenAI configuration error: %s", type(e).__name__, extra={"op": op})
                raise LLMUnavailableError("AI service misconfigured (check endpoint, key and deployment names)",
                                          "AI_CONFIG_ERROR")
            except openai.RateLimitError as e:
                last, kind = e, "rate_limit_429"
                wait = _retry_after_seconds(e)
            except openai.APITimeoutError as e:  # subclass of APIConnectionError: catch first
                last, kind, wait = e, "timeout", None
            except openai.APIConnectionError as e:
                last, kind, wait = e, "connection_error", None
            except openai.InternalServerError as e:
                last, kind, wait = e, f"server_error_{getattr(e, 'status_code', 500)}", None

            if attempt == attempts:
                break
            if wait is None:
                wait = min(2 ** (attempt - 1), 8) + random.uniform(0, 0.5)  # 1s, 2s, 4s (+ jitter)
            wait = min(wait, 20)
            log.warning("Azure OpenAI %s on %s; retry %s/%s in %.1fs", kind, op, attempt, attempts - 1, wait,
                        extra={"op": op, "error_kind": kind, "attempt": attempt})
            self._sleep(wait)
        log.error("Azure OpenAI unavailable after %s attempts: %s", attempts, type(last).__name__, extra={"op": op})
        if isinstance(last, openai.RateLimitError):
            raise LLMUnavailableError("The AI service is busy (rate limited). Please try again shortly.",
                                      "AI_RATE_LIMITED")
        if isinstance(last, openai.APITimeoutError):
            raise LLMUnavailableError("The AI service timed out. Please try again.", "AI_TIMEOUT")
        raise LLMUnavailableError("The AI service is temporarily unavailable. Please try again.")

    # ------------------------------------------------------------ chat
    def chat(self, messages: list[dict], *, temperature: float, top_p: float, max_tokens: int,
             response_format: dict | None = None, tools: list | None = None, purpose: str = "chat") -> ChatResult:
        kwargs: dict[str, Any] = {"model": self.s.chat_deployment, "messages": messages, self.token_param: max_tokens}
        if self.sampling_supported is not False:
            kwargs.update(temperature=temperature, top_p=top_p)
        if response_format:
            kwargs["response_format"] = response_format
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        start = time.perf_counter()
        try:
            resp = self._with_retry(f"chat:{purpose}", lambda: self.client.chat.completions.create(**kwargs))
            if "temperature" in kwargs:
                self.sampling_supported = True
        except UnsupportedParamError as e:
            log.warning("deployment %s rejects %s; using model default sampling (temperature=1) from now on",
                        self.s.chat_deployment, e.param, extra={"requested_temperature": temperature})
            self.sampling_supported = False
            kwargs.pop("temperature", None)
            kwargs.pop("top_p", None)
            resp = self._with_retry(f"chat:{purpose}", lambda: self.client.chat.completions.create(**kwargs))
        latency = round((time.perf_counter() - start) * 1000, 1)
        choice = resp.choices[0]
        u = resp.usage
        details = getattr(u, "completion_tokens_details", None) if u else None
        result = ChatResult(message=choice.message, finish_reason=choice.finish_reason or "",
                            prompt_tokens=u.prompt_tokens if u else 0, completion_tokens=u.completion_tokens if u else 0,
                            total_tokens=u.total_tokens if u else 0, latency_ms=latency, raw=resp,
                            sampling_applied="temperature" in kwargs,
                            reasoning_tokens=getattr(details, "reasoning_tokens", 0) or 0)
        # LLM fundamentals: token usage of EVERY call is logged (read from the API response `usage` field)
        log.info("llm chat call", extra={
            "purpose": purpose, "deployment": self.s.chat_deployment, "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens, "reasoning_tokens": result.reasoning_tokens,
            "total_tokens": result.total_tokens, "finish_reason": result.finish_reason, "latency_ms": latency,
            "temperature": temperature if result.sampling_applied else "model-default(1)",
            "top_p": top_p if result.sampling_applied else "model-default", "max_completion_tokens": max_tokens,
            "est_cost_usd": self.s.cost_usd(result.prompt_tokens, result.completion_tokens)})
        if result.finish_reason == "content_filter":
            raise ContentFilteredError("completion")
        return result

    # ------------------------------------------------------------ embeddings
    def embed(self, texts: list[str], purpose: str = "embed") -> tuple[list[list[float]], int]:
        start = time.perf_counter()
        resp = self._with_retry(f"embed:{purpose}", lambda: self.embed_client.embeddings.create(
            model=self.s.embedding_deployment, input=texts))
        tokens = resp.usage.total_tokens if resp.usage else 0
        log.info("llm embedding call", extra={
            "purpose": purpose, "deployment": self.s.embedding_deployment, "inputs": len(texts),
            "embedding_tokens": tokens, "latency_ms": round((time.perf_counter() - start) * 1000, 1),
            "est_cost_usd": self.s.cost_usd(0, 0, tokens)})
        return [d.embedding for d in sorted(resp.data, key=lambda d: d.index)], tokens
