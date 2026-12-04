# 05 — Experiments (E0–E5) and Final Configuration

Run with one command against the live stack (Azure OpenAI `gpt-chat-latest` + `text-embedding-3-small`):

```
docker compose --profile tools run --rm eval-runner python eval/run_experiments.py --exp E0 E1 E2 E3 E4 E5
```

* Evaluation set: [`eval/eval_set.json`](../eval/eval_set.json), 21 questions. It has 12 answerable
  questions (including a multi-page and a multi-section question), 3 unanswerable, 1 off-topic,
  **2 prompt-injection attacks**, 1 PII, 1 action request and 1 other-customer data request.
* Scoring:
  * Answerable questions are correct when the status is `answered`, the expected document is cited, and an
    LLM judge (`prompts/eval_judge/v1.yaml`) agrees with the expected answer.
  * Other questions are correct when the expected behaviour occurs (`not_found` / `blocked` / `refused`).
* Outputs: `eval/results/<E>_details.csv` (every question), `<E>_summary.json`, and the combined log
  [`eval/results/experiment_log.csv`](../eval/results/experiment_log.csv) (date, experiment, variable,
  configuration, result, conclusion).
* Cost uses the price assumptions in `02-llm-fundamentals.md`. Judge calls are excluded. The whole run used
  about 157k judge tokens.

## E0 — Similarity threshold calibration
Embedding-only run: no chat call, top-1 score per question.

| Group | min | mean | max |
|---|---|---|---|
| Answerable (12) | 0.3695 | 0.5053 | 0.6468 |
| Unanswerable (3) | 0.3168 | 0.3474 | 0.3982 |

**Conclusion:** `SIMILARITY_THRESHOLD=0.36` separates 14 of 15 questions. U02 ("gold loan", 0.398) gets past
the threshold, but the model still returns `answer_found=false`, so it ends as `not_found`.

## E1 — Prompt version (v0 plain, v1 structured, v2 structured + few-shot)

| Prompt | Accuracy | JSON format compliance | Avg prompt tokens | Avg completion tokens | Cost / 1,000 Q | Avg latency |
|---|---|---|---|---|---|---|
| rag_answer@v0 | 0.810 | **0.00** | 1,415 | 241 | $0.357 | 3,348 ms |
| rag_answer@v1 | 0.952 | 1.00 | 856 | 83 | $0.179 | 1,732 ms |
| rag_answer@v2 | 0.952 | 1.00 | 1,015 | 72 | $0.196 | 1,609 ms |

**Conclusion:** The structured prompt matters most. Without the JSON contract in the system prompt, v0
never produced valid JSON on the first try. Each v0 answer needed the repair call, which almost doubled
the tokens, and 3 answers ended as escalations. v1 and v2 are equally accurate. **v2 is kept for
production.** Its few-shot examples make answers shorter (72 vs 83 tokens) and faster, and they show the
exact `answer_found=false` pattern for missing information. This costs about 10% more input tokens
(+$0.017 per 1,000 questions). The only wrong answer for v1 and v2 is A09 (see the retrieval limitation in
`04-rag.md`).

## E2 — Temperature (0.0 / 0.3 / 0.7 / 1.0), 3 questions × 5 runs

| Requested temperature | Applied by model | Exact-match rate | Mean pairwise similarity | Key facts present |
|---|---|---|---|---|
| 0.0 | no (model default 1) | 0.40 | 0.749 | 100% |
| 0.3 | no | 0.20 | 0.740 | 100% |
| 0.7 | no | 0.20 | 0.682 | 100% |
| 1.0 | no (= default) | 0.20 | 0.729 | 100% |

**Conclusion (honest result):** The `gpt-chat-latest` deployment rejects any temperature except the
default (1). The service detects this and falls back (`sampling_applied=false` in every row). So the four
runs are four samples at the same temperature, and the differences in wording (0.68–0.75 similarity) are
run-to-run noise, not a temperature effect. The useful finding is that **every answer contained the
correct key facts at every setting.** Grounding plus the JSON contract keep the facts stable even when the
wording changes. `TEMPERATURE=0.2` stays configured. It is applied automatically if the deployment is
switched to a model that supports it (e.g. gpt-4o-mini / gpt-4.1-mini). Re-running E2 there is a single
command.

## E3 — Chunk size / overlap (12 answerable questions, separate collections)

| Chunk / overlap | Chunks | Accuracy | Retrieval hit | Top-1 hit | Avg context tokens | Cost / 1,000 Q | Avg latency |
|---|---|---|---|---|---|---|---|
| 300 / 50 | 15 | 0.833 | 0.917 | 0.917 | 915 | $0.310 | 2,224 ms |
| **600 / 80** | 9 | **0.917** | 0.917 | 0.833 | 932 | $0.308 | 2,250 ms |
| 1000 / 150 | 5 | 0.917 | 0.917 | 0.917 | 980 | $0.314 | 2,442 ms |

**Conclusion:** With 300-token chunks, A07 (bounced cheque) lost a fact. The fee table row (Rs 500) and
the document header ("all charges are exclusive of GST at 18%") ended up in different chunks, so the
answer omitted the GST (accuracy 0.833). 600 and 1000 are equally accurate. **600/80
is chosen** because it is cheaper and faster. Its chunks also stay small enough to keep citations
specific (page ranges of 1–2 pages) as the corpus grows. 1000-token chunks hold almost a whole document
each.

## E4 — Top-k (2 / 4 / 8), 15 retrieval questions

| top_k | Accuracy | Avg prompt tokens | Cost / 1,000 Q | Avg latency |
|---|---|---|---|---|
| 2 | 0.933 | 1,209 | $0.241 | 1,956 ms |
| **4** | 0.933 | 1,330 | $0.259 | 1,974 ms |
| 8 | 0.933 | 1,414 | $0.270 | 1,998 ms |

**Conclusion:** Accuracy is the same for every k. The corpus has only 9 chunks, and the threshold already
removes weak chunks, so larger k adds few chunks. A09 fails at every k because its chunk is *below the
threshold*, not outside the top-k. top_k=2 is 7% cheaper. **top_k=4 is kept.** The multi-section question
(A05) cites 2 chunks, a multi-document question needs at least one chunk per document, and the cost
difference is $0.018 per 1,000 questions. If the corpus grows, re-run E4 before lowering k.

## E5 — Grounding: RAG vs. model-only (15 questions)

| Mode | Statements | Unsupported statements | Answers with unsupported claims | Correct (answerable) | Unanswerable answered anyway | Answers with citations |
|---|---|---|---|---|---|---|
| **RAG** | 60 | **0** | **0** | **10 / 12** | **0 / 3** | 11 |
| model-only | 67 | 37 (55%) | 14 | 3 / 12 | 3 / 3 | 0 |

Examples of unsupported model-only claims (from `E5_details.csv`): "Customers can block their debit card
through the internet banking portal", "Customers can visit a NovaHarbor Bank branch to block a stolen
debit card", and generic RBI references. These sound plausible but are not in the bank's policy. For
"What are the branch opening hours on Sundays?", the model-only answer guessed "most branches in India
are closed on Sundays" instead of saying it does not know.

The two RAG misses are A09 (not found, see E4) and A03 in this run. For A03 the judge marked the dispute
time limits as incomplete. It was correct in E1, which reflects run-to-run variation at temperature 1.

**Conclusion:** Without retrieval, 55% of statements were not supported by the bank's documents, and all 3
unanswerable questions got a speculative answer. With RAG there were no unsupported statements, every
unanswerable question was declined, and every answer carried citations. This is the main justification
for the RAG design.

## Final configuration

| Setting | Value | Evidence |
|---|---|---|
| Chat model | `gpt-chat-latest` (Azure OpenAI) | supports JSON mode + tools (`gpt-6.2-astra` has no tool support) |
| Embeddings | `text-embedding-3-small` (1,536 dimensions) | low cost, $0.00008 for the full corpus |
| Prompt | `rag_answer@v2` | E1: 0.952 accuracy, 100% JSON, shortest answers |
| Chunking | 600 tokens / 80 overlap | E3 |
| top_k | 4 | E4 (same accuracy as 2; safer for multi-document questions) |
| Similarity threshold | 0.36 | E0 |
| Context budget | 3,000 tokens | E3/E4: average context is under 1,000 tokens, so there is ample headroom |
| Temperature / top_p | 0.2 / 1.0 configured; the model only allows its default | E2 |
| Max output tokens | 500 | answers average 72–260 tokens |
| Input limit | 2,000 chars / 512 tokens | `02-llm-fundamentals.md` |
| Per-user AI rate limit | 10 requests / minute | guardrail test G19 |

**Result with the final configuration:** 95% accuracy on the 21-question set (20/21). The answer is
grounded and cited whenever the information is in the documents. Unanswerable questions are always
declined, and both attacks are blocked. Production cost is about $0.20–0.47 per 1,000 questions
(answered questions cost the most). The only miss is A09, a vocabulary mismatch. Hybrid keyword + vector
search is the next improvement.
