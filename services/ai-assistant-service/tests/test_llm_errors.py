"""Error handling: 429 rate limit, timeout and content filter, with retry and back-off."""
from types import SimpleNamespace

import httpx
import openai
import pytest

from app.config import Settings
from app.llm import AzureLLM, ContentFilteredError, LLMUnavailableError
from conftest import chat_response

REQ = httpx.Request("POST", "https://example.openai.azure.com/openai/deployments/x/chat/completions")


def rate_limit(retry_after="2"):
    resp = httpx.Response(429, request=REQ, headers={"retry-after": retry_after})
    return openai.RateLimitError("Too Many Requests", response=resp, body=None)


def content_filter_400():
    body = {"code": "content_filter", "message": "The response was filtered", "innererror": {
        "code": "ResponsibleAIPolicyViolation"}}
    return openai.BadRequestError("filtered", response=httpx.Response(400, request=REQ), body=body)


class FakeClient:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls += 1
        out = self.outcomes.pop(0)
        if isinstance(out, Exception):
            raise out
        return out


def make(outcomes, retries=3):
    sleeps = []
    s = Settings()
    s.llm_max_retries = retries
    s.chat_deployment = "gpt-test"
    client = FakeClient(outcomes)
    return AzureLLM(s, client=client, sleep=sleeps.append), client, sleeps


def call(llm):
    return llm.chat([{"role": "user", "content": "hi"}], temperature=0, top_p=1, max_tokens=10)


def test_429_is_retried_honouring_retry_after():
    llm, client, sleeps = make([rate_limit("2"), rate_limit("3"), chat_response("ok")])
    assert call(llm).content == "ok"
    assert client.calls == 3
    assert sleeps == [2.0, 3.0]


def test_429_exhausted_returns_unavailable():
    llm, client, _ = make([rate_limit("1")] * 4, retries=3)
    with pytest.raises(LLMUnavailableError) as e:
        call(llm)
    assert e.value.code == "AI_RATE_LIMITED" and client.calls == 4


def test_timeout_retried_with_exponential_backoff():
    llm, client, sleeps = make([openai.APITimeoutError(request=REQ), openai.APITimeoutError(request=REQ),
                                chat_response("ok")])
    assert call(llm).content == "ok"
    assert 1 <= sleeps[0] < 1.6 and 2 <= sleeps[1] < 2.6   # 1s, 2s (+ jitter)


def test_timeout_exhausted():
    llm, _, _ = make([openai.APITimeoutError(request=REQ)] * 3, retries=2)
    with pytest.raises(LLMUnavailableError) as e:
        call(llm)
    assert e.value.code == "AI_TIMEOUT"


def test_server_error_retried():
    err = openai.InternalServerError("boom", response=httpx.Response(503, request=REQ), body=None)
    llm, client, _ = make([err, chat_response("ok")])
    assert call(llm).content == "ok" and client.calls == 2


def test_prompt_content_filter_not_retried():
    llm, client, _ = make([content_filter_400(), chat_response("never")])
    with pytest.raises(ContentFilteredError) as e:
        call(llm)
    assert e.value.where == "prompt" and client.calls == 1


def test_completion_content_filter():
    llm, _, _ = make([chat_response("", finish_reason="content_filter")])
    with pytest.raises(ContentFilteredError) as e:
        call(llm)
    assert e.value.where == "completion"


def test_auth_error_is_config_error_and_not_retried():
    err = openai.AuthenticationError("bad key", response=httpx.Response(401, request=REQ), body=None)
    llm, client, _ = make([err])
    with pytest.raises(LLMUnavailableError) as e:
        call(llm)
    assert e.value.code == "AI_CONFIG_ERROR" and client.calls == 1


def test_unsupported_temperature_falls_back_to_model_default():
    err = openai.BadRequestError("Unsupported value: 'temperature' does not support 0.1 with this model. Only the "
                                 "default (1) value is supported.", response=httpx.Response(400, request=REQ),
                                 body={"param": "temperature", "code": "unsupported_value"})
    llm, client, _ = make([err, chat_response("ok"), chat_response("ok2")])
    seen = []
    orig = client._create
    client.chat.completions.create = lambda **kw: (seen.append(kw), orig(**kw))[1]
    r = call(llm)
    assert r.content == "ok" and r.sampling_applied is False and "temperature" not in seen[-1]
    assert "max_completion_tokens" in seen[-1] and "max_tokens" not in seen[-1]
    call(llm)                                  # remembered: no second failed attempt
    assert client.calls == 3 and "temperature" not in seen[-1]