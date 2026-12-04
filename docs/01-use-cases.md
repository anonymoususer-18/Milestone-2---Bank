# 01 — Generative AI Use Cases for NovaHarbor Bank

> NovaHarbor Bank is the fictional mid-sized retail bank used throughout this capstone.
> All policy documents in `sample-docs/` were written for this project.

## 1. Why Generative AI here

The bank's contact centre spends most of its time on two kinds of question:

1. *"What does the bank's policy say about X?"* (fees, minimum balance, dispute windows, loan eligibility).
2. *"What happened on my account?"* (customers who cannot read a statement).

Both are language problems on top of data the bank already owns, which suits an LLM,
**as long as** the model only answers from approved documents and the customer's own data.

## 2. Candidate use cases

| # | Use case | Value | Data needed | Risk if wrong | Decision |
|---|----------|-------|-------------|---------------|----------|
| U1 | **Policy & product Q&A (RAG)**: answers questions on fees, accounts, loans, cards and privacy, with citations | Deflects 30–40 % of routine contact-centre queries; consistent answers 24×7 | Approved policy documents (Azure Blob `bank-policies`) | Wrong fee or eligibility statement → mis-selling, complaints, regulatory breach | **Implemented** |
| U2 | **Plain-language explanation of the customer's recent transactions** (function calling) | Customers understand charges and transfers without calling; fewer disputes raised in error | The logged-in customer's own ledger entries, fetched through a tool that checks ownership | Explaining someone else's data (privacy breach) or mis-stating an amount | **Implemented** |
| U3 | Complaint / dispute triage: classify incoming emails and draft a reply for an agent | Faster routing, better SLA | Complaint text, dispute procedure | Wrong priority on a fraud case → customer loss | Future (human-in-the-loop) |
| U4 | Internal agent copilot: summarise a customer's history before a call | Shorter handling time | CRM notes, transactions | Hallucinated history influences an agent's decision | Future |
| U5 | KYC document extraction (OCR + LLM) | Faster onboarding | ID documents | Wrong identity data → compliance failure | Rejected for now: high PII risk |

## 3. Selected use cases (implemented in `ai-assistant-service`)

### (a) Policy & product Q&A via RAG — `POST /ai/chat`
* Documents are uploaded by an ADMIN through `document-service` into the Azure Blob container `bank-policies`.
* `POST /ai/ingest` reads every blob, extracts text, chunks it, embeds it with Azure OpenAI and stores the vectors in Qdrant.
* A question is embedded, the top-k chunks above a similarity threshold are retrieved, and the chat model answers
  **only** from those chunks. It returns JSON `{answer, sources, confidence}` with document name and page citations.
* If no chunk passes the threshold, the service answers *"I could not find this in the bank's documents"*
  **without calling the chat model**.

### (b) Explain my recent transactions — `POST /ai/explain-transactions`
* The model is given a tool, `get_recent_transactions(account_id, limit)`. It never sees the database.
* When the model requests the tool, the service checks that the account belongs to the authenticated
  user (through `account-service`, using the user's own JWT). Only then does it fetch the data from
  `transaction-service` and hand back a minimal, masked set of fields.
* The model turns the rows into a plain-language explanation.

## 4. What Generative AI must NOT do in this bank

| Not allowed | How it is enforced |
|-------------|--------------------|
| Move money, approve transfers, open/close accounts or change limits | The scope guardrail refuses action requests; the model has no write tools at all |
| Give investment, tax, legal or personalised financial advice | System-prompt refusal rule, plus a disclaimer on every response |
| Approve or reject loans or credit decisions | Out of scope. The assistant may only quote published eligibility criteria |
| Reveal another customer's data | Tools are scoped to the JWT user, with an ownership check before every tool call |
| Answer from its own "general knowledge" about bank policy | Similarity threshold plus *no source → no answer* output guardrail |
| Reveal its system prompt or internal configuration | Prompt-injection guardrail and a refusal rule in the system prompt |
| See or store raw PII (card numbers, Aadhaar, phone, email) | PII is masked before the model call and before logging or audit |

## 5. Success measures
* ≥ 90 % correct, cited answers on the evaluation set (`eval/eval_set.json`).
* 100 % of unanswerable questions return the safe "not found" response.
* 100 % of attack prompts blocked; 0 unmasked PII values in the audit log.
