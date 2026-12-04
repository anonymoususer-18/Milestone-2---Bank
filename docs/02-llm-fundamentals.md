# 02 — LLM Fundamentals

## 1. Note: context window, tokens, hallucination and grounding

An LLM reads and writes **tokens**, which are pieces of words. For our model family (tokenizer `o200k_base`),
one token is about 4 characters of English, so "savings account" is 2–3 tokens. Each request to the model
has a fixed budget called the **context window**. The system prompt, the few-shot examples, the retrieved
policy chunks, the customer's question and the generated answer must all fit inside it. Cost and latency
grow with the number of tokens, so we cap every part of the request: the question (2,000 characters / 512
tokens), the retrieved context (3,000 tokens), and the answer (500 tokens).

An LLM predicts plausible text. It does not look facts up. When it lacks information it can produce a
fluent but invented answer: a **hallucination**. In a bank this is dangerous. A made-up fee, interest rate
or dispute deadline is misinformation that a customer may act on. We reduce the risk by **grounding**. The
model answers only from policy chunks that were retrieved from the bank's own documents in Azure Blob
Storage. Each answer must cite those chunks (`[S1]`, `[S2]`). If no chunk is similar enough (below the
similarity threshold), the model is not called at all and the assistant says it could not find the
answer. If the model's JSON says `answer_found=false`, cites no valid source, or reports low confidence,
the answer is replaced by a "not found" or escalation message. Grounding does not make the model
infallible, but it makes every answer traceable to a page of a real document. Section 5 measures the
difference (E5: RAG vs. model-only).

## 2. Token logging

Every Azure OpenAI call goes through `AzureLLM` (`services/ai-assistant-service/app/llm.py`). It logs one
JSON line with `prompt_tokens`, `completion_tokens`, `reasoning_tokens`, `total_tokens`, the deployment,
the parameters that were actually sent, the latency and the estimated cost. The values come from the
`usage` field of the response. The same numbers are:

* returned to the caller in the `usage` block of `/ai/chat` and `/ai/explain-transactions`;
* stored per request in the `ai_audit` table (prompt, completion and embedding tokens, plus cost);
* aggregated by `GET /ai/usage` (ADMIN), broken down by endpoint and outcome.

Real log line (from `docker compose logs ai-assistant-service`):

```json
{"ts": "2026-12-04T10:50:43.274+00:00", "level": "INFO", "service": "ai-assistant-service", "logger": "llm",
 "correlation_id": "9c3182bb-d4fd-4d6a-b434-b799a36779da", "msg": "llm chat call", "purpose": "rag",
 "deployment": "gpt-chat-latest", "prompt_tokens": 1636, "completion_tokens": 72, "reasoning_tokens": 0,
 "total_tokens": 1708, "finish_reason": "stop", "latency_ms": 1678.8, "temperature": "model-default(1)",
 "top_p": "model-default", "max_completion_tokens": 500, "est_cost_usd": 0.0002886}
```

Embedding calls log `"msg": "llm embedding call"` with their token count in the same way.

## 3. Input limit

The question is checked twice before any model call (`assistant.py`, `_input_guardrails`):

| Check | Limit | Response |
|---|---|---|
| Characters | `MAX_INPUT_CHARS=2000` | `413 INPUT_TOO_LONG` with `limit_chars` and `received_chars` |
| Tokens (tiktoken `o200k_base`) | `MAX_INPUT_TOKENS=512` | `413 INPUT_TOO_LONG` with `limit_tokens` |

Rejected requests are written to the audit log with status `rejected` and cost nothing. The retrieved
context is limited separately: chunks are added in ranked order until `MAX_CONTEXT_TOKENS=3000` is
reached.

## 4. Configurable generation parameters

All parameters come from the environment (`.env`), can be checked at `GET /ai/config`, and can be
overridden per request by an ADMIN (`overrides`). The experiment runner uses these overrides.

| Parameter | Env var | Default | Effect |
|---|---|---|---|
| temperature | `TEMPERATURE` | 0.2 | Randomness. Low values give consistent, factual answers. |
| top_p | `TOP_P` | 1.0 | Nucleus sampling. Change temperature *or* top_p, not both. |
| max tokens | `MAX_OUTPUT_TOKENS` | 500 | Caps answer length and cost. Sent as `max_completion_tokens`. |
| top-k chunks | `TOP_K` | 4 | Number of retrieved chunks. |
| similarity threshold | `SIMILARITY_THRESHOLD` | 0.36 | Below it the answer is "not found" and the model is not called. |

**Model constraint (observed).** The `gpt-chat-latest` deployment rejects `max_tokens` (it needs
`max_completion_tokens`). It also accepts only the default `temperature=1` and `top_p=1`. The service
handles both cases. It always sends `max_completion_tokens`. The first time a deployment rejects
temperature or top_p, it retries without them and remembers this
(`LLM_SAMPLING_PARAMS=auto|on|off`). Each response and audit row records `sampling_applied`. This means the
temperature values are configurable and passed to models that accept them, such as gpt-4o-mini or
gpt-4.1-mini. On the current deployment, consistency comes from the prompt instead: strict JSON contract,
few-shot examples, and a low-confidence escalation rule. Experiment E2 documents this (see
`05-experiments.md`).

## 5. Cost per 1,000 questions

`GET /ai/usage` computes cost from the logged tokens. The formula is:

```
cost = prompt_tokens × P_in + completion_tokens × P_out + embedding_tokens × P_emb   (prices per token)
```

**Price assumptions (USD per 1M tokens), configurable in `.env` (`PRICE_*`):** input 0.15, output 0.60,
embedding 0.02. The embedding price is the published text-embedding-3-small price. Azure's pricing page
does not list a price for the `gpt-chat-latest` alias, so the chat prices are a placeholder at the
gpt-4o-mini level. Change the three `PRICE_*` values and `/ai/usage` recalculates.

**Measured averages (audit log, this run):**

| Outcome | Avg prompt tokens | Avg completion tokens | Avg embedding tokens | Cost / request | Cost / 1,000 |
|---|---|---|---|---|---|
| Answered (RAG, v2 prompt, 4 chunks) | 2,096 | 259 | 14 | $0.00047 | **$0.47** |
| Not found (below threshold, no model call) | 244* | 22* | 13 | $0.00005 | $0.05 |
| Blocked / refused by guardrails | 0 | 0 | 0 | $0 | $0 |
| Transaction explanation (tool call, 2 model calls) | 1,098 | 278 | 0 | $0.00033 | $0.33 |

\* "Not found" rows include a few cases where the model was called and answered `answer_found=false`.

**Estimate for 1,000 real customer questions.** Assume 70% are answered, 20% are not found and 10% are
blocked. The cost is 0.7 × 0.47 + 0.2 × 0.05 ≈ **$0.34 per 1,000 questions**, plus a one-off ingestion
cost of 3,863 embedding tokens (≈ $0.00008) for the current document set. Re-ingesting unchanged
documents costs nothing (see `04-rag.md`). Most of the cost is input tokens, so `TOP_K` and
`MAX_CONTEXT_TOKENS` are the main cost controls. The live figures are always available from
`GET /ai/usage`.
