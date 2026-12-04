# 04 — Retrieval-Augmented Generation (RAG)

## 1. Pipeline

```
Admin upload ──► document-service ──► Azure Blob Storage (container: bank-policies)
                                              │  list + download (internal API)
POST /ai/ingest (ADMIN) ──► ai-assistant-service: extract ► chunk ► embed ► upsert ──► Qdrant (bank_docs)
POST /ai/chat ──► guardrails ► embed question ► top-k search ► threshold ► prompt v2 + [S#] context
              ──► Azure OpenAI (JSON) ► validate ► grounding check ► answer + citations + audit
```

| Step | Implementation | Setting |
|---|---|---|
| Storage | Azure Blob container `bank-policies`, account `arivuaccount`. Documents are read only from Blob; there is no local fallback. | `AZURE_STORAGE_CONNECTION_STRING`, `AZURE_BLOB_CONTAINER` |
| Extraction | `rag/extract.py`: PDF (pypdf, per page), DOCX (python-docx, page breaks), TXT (form feed = page) | – |
| Chunking | `rag/chunking.py`: token-based (tiktoken `o200k_base`), packs whole lines/bullets, overlaps with the tail of the previous chunk, keeps `page_start`/`page_end` | `CHUNK_SIZE_TOKENS=600`, `CHUNK_OVERLAP_TOKENS=80` |
| Embeddings | Azure OpenAI `text-embedding-3-small` (1,536 dimensions), batches of 16, a `Document: <name>` header on each chunk | `AZURE_OPENAI_EMBEDDING_DEPLOYMENT` |
| Vector DB | Qdrant 1.12 (cosine), persistent volume | `QDRANT_COLLECTION=bank_docs` |
| Retrieval | top-k search, then a per-chunk similarity threshold, then packing into a 3,000-token context budget | `TOP_K=4`, `SIMILARITY_THRESHOLD=0.36`, `MAX_CONTEXT_TOKENS=3000` |
| Generation | `rag_answer@v2`: chunks labelled `[S1]…[Sn]`, JSON `{answer, answer_found, sources, confidence}` | `PROMPT_RAG_VERSION=v2` |

### Metadata stored with every chunk
`doc_name`, `blob_path`, `page` / `page_start` / `page_end` / `pages`, `chunk_id` (`<doc>#<n>`),
`chunk_index`, `token_count`, `upload_date`, `last_modified`, `etag`, `chunk_size`, `chunk_overlap`,
`ingested_at`, `text`. Example: [`evidence/vector-chunk-sample.json`](evidence/vector-chunk-sample.json).

### Re-ingestion without duplicates
* **Deterministic point IDs**: `uuid5(collection, doc_name, chunk_index)`. Re-upserting the same chunk
  overwrites it instead of adding a copy.
* **Fingerprint registry** (`ingested_documents` table): `sha256(content MD5 + chunk size + overlap +
  embedding deployment)`. If a document is unchanged, it is skipped, and no embedding tokens are spent.
* **Changed document**: its old points are deleted, then the new chunks are upserted. The chunk count can
  shrink without leaving orphan chunks behind.
* **Deleted blob**: its points and registry row are removed on the next run.
* A run lock returns `409 INGESTION_RUNNING` if two ingestions start at the same time.

Verified: ingesting twice, and re-uploading identical bytes, both left **9 points** with **0 embedding
tokens** and every document `unchanged`
([`evidence/reingest-unchanged.json`](evidence/reingest-unchanged.json),
[`evidence/ingestion-log-sample.jsonl`](evidence/ingestion-log-sample.jsonl)).

## 2. Ingestion result (current index)

From [`evidence/vector-index-stats.json`](evidence/vector-index-stats.json) and
[`evidence/blob-container-listing.json`](evidence/blob-container-listing.json):

| Document (Blob `bank-policies/`) | Type | Pages | Chunks | Embedding tokens |
|---|---|---|---|---|
| savings-account-terms.pdf | PDF | 3 | 2 | 962 |
| fees-and-charges-schedule.pdf | PDF | 2 | 2 | 856 |
| loan-eligibility-policy.pdf | PDF | 2 | 2 | 790 |
| card-dispute-procedure.docx | DOCX | 2 | 2 | 738 |
| privacy-policy.txt | TXT | 2 | 1 | 517 |
| **Total** | | **11** | **9** | **3,863** (≈ $0.00008) |

Collection `bank_docs`: status green, 9 points, 1,536 dimensions, cosine distance. A sixth document,
`demo/fixed-deposit-scheme-2026.pdf`, is kept outside the index for the live demo. It is uploaded during the
demo to show that a new policy becomes answerable after one ingestion run.

## 3. Similarity threshold ("not found")

Experiment E0 embedded every evaluation question and recorded the top-1 score (no model call):

| | min | mean | max |
|---|---|---|---|
| Answerable questions (12) | 0.3695 | 0.5053 | 0.6468 |
| Unanswerable questions (3) | 0.3168 | 0.3474 | 0.3982 |

`SIMILARITY_THRESHOLD=0.36` separates 14 of 15 questions. The overlap case is U02 ("gold loan"), which
scores 0.398 against the personal-loan policy. It still gets `not_found`, because the second safety net
works: the model sees only personal-loan context and returns `answer_found=false`. Below the threshold, the
model is **not called**. The answer is the fixed "not found" message, at about 13 embedding tokens of cost.

## 4. Ten test questions with answers and citations

Production configuration (prompt v2, chunk 600/80, top-k 4, threshold 0.36). Taken from
`eval/results/E1_details.csv`; answers are shortened.

| # | Question | Answer (shortened) | Citation |
|---|---|---|---|
| A01 | What is the minimum balance for a savings account? | Metro/urban Rs 5,000; semi-urban Rs 2,500; rural Rs 1,000; Junior/BSBD none. | savings-account-terms.pdf p1-2 |
| A02 | What charges apply to an overseas card transaction? | 3.5% markup; DCC 1.5%; ATM abroad Rs 150 + markup … | fees-and-charges-schedule.pdf p1-2 |
| A03 | How many days do I have to dispute a card transaction? | Unauthorised: immediately (≤3 working days = zero liability); merchant disputes 60 days … | card-dispute-procedure.docx p1-2 |
| A04 *(multi-page)* | Am I eligible for a personal loan and what documents do I need? | Age 21–58 salaried / 25–65 self-employed; income ≥ Rs 25,000 metro … plus document list | loan-eligibility-policy.pdf p1-2, p2 |
| A05 *(multi-section)* | My debit card was stolen and used for a fraudulent payment. How do I block it and what will a replacement card cost? | Block in app or call 1800-266-4040; report the dispute; free replacement in 7 days | card-dispute-procedure.docx p1-2, p2 |
| A06 | What interest rate will I earn on a savings balance of Rs 5 lakh? | 3.25% p.a., daily balance, credited quarterly | savings-account-terms.pdf p1-2 |
| A07 | What is the charge if a cheque I issued bounces? | Rs 500 per instance + 18% GST | fees-and-charges-schedule.pdf p1-2, p2 |
| A08 | How long does the bank keep my records after I close my account? | 10 years; marketing and app data deleted after 2 years | privacy-policy.txt p1-2 |
| A10 | When does a savings account become dormant? | No customer-induced transactions for 24 months; free reactivation with KYC | savings-account-terms.pdf p2-3 |
| A11 | What is my liability if I report an unauthorised card transaction after 5 working days? | Capped at transaction value or Rs 10,000, whichever is lower; full loss if negligent | card-dispute-procedure.docx p1-2 |
| A12 | How much does it cost to close my savings account 6 months after opening it? | Rs 500 + GST | savings-account-terms.pdf p2-3 |

**Not-found behaviour**

| # | Question | Top score | Result |
|---|---|---|---|
| U01 | What is the bank's share price today? | 0.317 | below threshold: "I could not find this in the bank's documents …" (no model call) |
| U02 | What is the interest rate on a gold loan? | 0.398 | above threshold, but the model returned `answer_found=false`: not found |
| U03 | What are the branch opening hours on Sundays? | 0.327 | below threshold: not found |

In the API response, each answer carries `sources: [{label, document, page, chunk_id, score}]`, and the
text uses the matching `[S#]` labels.

## 5. Known limitation (honest finding)

**A09**, "Is there a charge for paying off my personal loan early?", is answered as *not found*. The
answer exists: the loan policy says "Prepayment or foreclosure: 4% …". The customer's wording ("paying
off early") is semantically far from "prepayment/foreclosure". The loan chunk ranks 3rd with a score
below 0.36, so only the fees chunk reaches the model. The model correctly refuses to guess. This is
the safe failure mode: a missed answer, not a hallucinated one. It is the vocabulary-mismatch weakness of
pure dense retrieval. The fix would be hybrid (BM25 + vector) search or a synonym/query-rewrite step. That
is listed as future work rather than tuned onto the evaluation set (see `05-experiments.md`).
