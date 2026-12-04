# NovaHarbor Bank: Architecture Document

*EY AI Training, Assessment 2 capstone. Deliverable D2.*

## 1. Overview

NovaHarbor is a retail-banking prototype built as **8 independently deployable microservices**, plus an
AI assistant ("Harbor Assist") that answers policy questions from approved documents (RAG) and explains a
customer's own transactions (function calling). The whole system runs locally with **one command**,
`docker compose up -d --build`. Azure is used only for **Azure OpenAI** (chat and embeddings) and **Azure Blob
Storage** (the policy documents).

| Concern | Choice | Why |
|---|---|---|
| Language / framework | Python 3.12 + FastAPI, for every service | Same stack keeps 8 services maintainable; automatic OpenAPI per service |
| Relational stores | PostgreSQL 16, **one container per service** | Strict data ownership; no shared database |
| Messaging | RabbitMQ 3.13 (topic exchange `bank.events`) | Durable queues and a dead-letter queue; the transfer API never waits on notifications |
| Vector DB | Qdrant 1.12 (local container, cosine) | Simple REST API, payload filters for re-ingestion, built-in dashboard for evidence |
| LLM | Azure OpenAI chat deployment + embedding deployment | Mandatory constraint |
| Document store | Azure Blob Storage, container `bank-policies` | Mandatory constraint |

## 2. Service diagram

```mermaid
flowchart TB
    client["Client: Web app (/), Postman, smoke tests"] --> gw
    subgraph local["Docker Compose network: bank-net"]
      gw["api-gateway<br/>routing · JWT validation · rate limit · correlation ID"]
      gw -- "GET /auth/validate (cached 30s)" --> auth
      gw --> auth & cust & acc & txn & notif & doc & ai
      auth["auth-service"] --- authdb[("auth-db<br/>users")]
      cust["customer-service"] --- custdb[("customer-db<br/>customers")]
      acc["account-service"] --- accdb[("account-db<br/>accounts, balance_operations")]
      txn["transaction-service"] --- txndb[("transaction-db<br/>transactions, ledger_entries, outbox")]
      notif["notification-service"] --- notifdb[("notification-db<br/>notifications")]
      ai["ai-assistant-service"] --- aidb[("ai-db<br/>ai_audit, ingested_documents")]
      ai --- qdrant[("Qdrant<br/>bank_docs collection")]
      doc["document-service"]
      acc -- "REST: profile check" --> cust
      txn -- "REST: ownership + idempotent postings" --> acc
      ai -- "REST: list/read blobs" --> doc
      ai -- "REST tools (user JWT)" --> acc & txn
      txn -- "outbox → transfer.completed" --> mq{{"RabbitMQ<br/>bank.events"}}
      auth -- "user.login" --> mq
      mq --> notif
    end
    doc --> blob[("Azure Blob Storage<br/>bank-policies")]
    ai --> aoai["Azure OpenAI<br/>chat + embedding deployments"]
```

The same picture in plain text:

```
Client ──► api-gateway ──(validate JWT)──► auth-service ── auth-db
              │
   ┌──────────┼──────────────┬──────────────────┬───────────────────┬────────────────────┐
customer   account       transaction         document-service      ai-assistant-service
service    service       service                  │                  │      │        │
   │          │  ▲            │  │                 ▼                  ▼      ▼        ▼
customer-db  account-db       │  transaction-db  Azure Blob        Qdrant  Azure    ai-db
   ▲          │  └─postings───┘  + outbox        (bank-policies)    ▲    OpenAI  (audit)
   └─profile──┘                     │                               └─ ingestion: read, chunk, embed, index
                                    ▼
                         RabbitMQ (bank.events) ──► notification-service ── notification-db
```

## 3. Services and data ownership

| Service | Responsibility | Owns (only it reads/writes) | Public endpoints (via gateway) |
|---|---|---|---|
| **api-gateway** | Single entry point: routing, token validation with auth-service (30 s cache), sliding-window rate limit (300/min per user/IP), correlation IDs, aggregated health, serves the web app (sign-in page, role-based customer and admin pages) | nothing | `/health/all`, `/ui` |
| **auth-service** | Register, login, JWT issue (HS256, 60 min) and validation; roles CUSTOMER and ADMIN; bootstraps ADMIN from env; publishes `user.login` | `auth-db.users` (PBKDF2-SHA256 hashes) | `POST /auth/register`, `POST /auth/login`, `GET /auth/validate`, `GET /auth/me` |
| **customer-service** | Customer profile and KYC status | `customer-db.customers` | `POST /customers`, `GET/PUT /customers/me`, `GET /customers/{id}`, `PATCH /customers/{id}/kyc` (ADMIN) |
| **account-service** | Open account (12-digit number, balance 0), list, view balance; **sole owner of balances** | `account-db.accounts`, `balance_operations` | `POST /accounts`, `GET /accounts`, `GET /accounts/{id}` |
| **transaction-service** | Deposit, withdraw, transfer (idempotent), statement with running balance; event outbox | `transaction-db.transactions`, `ledger_entries`, `outbox` | `POST /transactions/{deposit,withdraw,transfer}`, `GET /accounts/{id}/statement?from=&to=` |
| **notification-service** | Consumes events and records notifications | `notification-db.notifications` | `GET /notifications`, `GET /notifications/all` (ADMIN) |
| **document-service** | Upload, list, fetch and delete policy documents (ADMIN only); validates type, size and magic bytes | Azure Blob container `bank-policies` | `POST/GET /documents`, `GET/DELETE /documents/{name}` |
| **ai-assistant-service** | RAG Q&A, transaction explanation (tools), prompt management, guardrails, audit, usage and cost | Qdrant collection(s), `ai-db.ai_audit`, `ingested_documents` | `POST /ai/chat`, `POST /ai/explain-transactions`, `POST /ai/ingest`, `GET /ai/{index/stats,audit,usage,prompts,config}` |

**Why no shared database:** each service can change its schema, scale and fail independently. If
transaction-service could update `accounts.balance` directly, two services would own the same invariant
("balance ≥ 0, changed exactly once per transaction") and neither could guarantee it. Here only
account-service changes balances, and everyone else must ask it.

**Service-to-service endpoints** live under `/internal/*`. They require an `X-Internal-Api-Key`, and the
gateway refuses to route them (404). Every service **also verifies the JWT signature itself**, so it does
not rely only on the gateway (defence in depth).

## 4. Key flows

### 4.1 Transfer (atomic, idempotent, event-driven)

```mermaid
sequenceDiagram
    participant C as Client
    participant G as api-gateway
    participant T as transaction-service
    participant A as account-service
    participant Q as RabbitMQ
    participant N as notification-service
    C->>G: POST /transactions/transfer {request_id, from, to_account_number, amount}
    G->>G: validate JWT (auth-service), rate limit, X-Correlation-ID
    G->>T: forward
    T->>A: GET /accounts/{from} (user JWT) → 403 if not owner
    T->>T: request_id seen? COMPLETED → return original (200, idempotent_replay)
    T->>T: INSERT transaction PENDING (request_id UNIQUE)
    T->>A: POST /internal/postings {op_id=tx.id, [-amt from, +amt to]}
    A->>A: one DB tx: SELECT … FOR UPDATE (ordered), check funds, update both, store op_id
    A-->>T: balances (or 422 INSUFFICIENT_FUNDS)
    T->>T: one DB tx: ledger entries + COMPLETED + outbox row
    T-->>C: 201 Created (does not wait for notification)
    T--)Q: outbox publisher (1 s loop) → transfer.completed (persistent, confirmed)
    Q--)N: durable queue → notification rows for sender and receiver
```

* **Atomicity:** both legs are applied in one PostgreSQL transaction inside account-service, so a failure
  leaves neither applied.
* **Idempotency at two levels:** `transactions.request_id` is UNIQUE (the client key), and
  `balance_operations.op_id` is the primary key (the internal key). Replaying a request, or retrying after a
  timeout, can never debit twice. A replay with a different payload returns `409 IDEMPOTENCY_CONFLICT`.
* **If account-service times out:** the transaction stays PENDING and the client gets
  `503 RETRY_WITH_SAME_REQUEST_ID`. The retry resumes with the same `op_id`, which account-service
  deduplicates.
* **If notification-service is down:** events wait in the durable queue and are processed when it
  restarts. If RabbitMQ is down, events wait in the transactional outbox. Consumption is idempotent:
  `(event_id, user_id)` is UNIQUE. Failed messages go to a dead-letter queue.

### 4.2 Correlation IDs and errors
The gateway accepts or creates `X-Correlation-ID`, forwards it on every hop (including inside RabbitMQ
events), and every service logs it in structured JSON. One transfer can be traced through the gateway,
transaction-service, account-service and notification-service with
`docker compose logs | findstr <id>`. Every error uses one format:
`{"error": {"status", "code", "message", "correlation_id", "details"}}`. Synchronous calls use a 5 s
timeout and map failures to 503/504 with a clear message.

### 4.3 AI flow: policy Q&A (RAG)

```mermaid
sequenceDiagram
    participant U as Customer
    participant AI as ai-assistant-service
    participant V as Qdrant
    participant O as Azure OpenAI
    participant D as ai-db (audit)
    U->>AI: POST /ai/chat {question}
    AI->>AI: per-user rate limit · max input (2,000 chars / 512 tokens)
    AI->>AI: PII masking → injection check → human-request check → scope check
    AI->>O: embed(masked question)
    AI->>V: top-k cosine search
    alt no chunk ≥ similarity threshold
        AI-->>U: "I could not find this in the bank's documents" (chat model NOT called)
    else context found
        AI->>O: chat(rag_answer@v2 + [S1..Sk] context), response_format=json_object
        AI->>AI: validate JSON {answer, answer_found, sources, confidence} (1 repair retry)
        AI->>AI: no valid source → no answer · re-mask PII · low confidence → escalate
        AI-->>U: answer + citations (document, page) + usage + disclaimer
    end
    AI->>D: audit row (masked question, template version, tokens, sources, guardrail outcome)
```

### 4.4 AI flow: ingestion
`POST /ai/ingest` (ADMIN) → list blobs through document-service → for each blob compute a fingerprint
(MD5/ETag, chunk settings, embedding deployment) → **skip if unchanged** → otherwise download, extract text
per page (PDF pages, DOCX page breaks, TXT form feeds), chunk by tokens with overlap, embed in batches of 16,
**delete the document's old points, then upsert points with deterministic UUIDv5 ids** → blobs deleted from
storage are removed from the index. Re-running never duplicates chunks.

### 4.5 AI flow: explain my transactions (function calling)
The model receives two tools, `list_my_accounts()` and `get_recent_transactions(account_id, limit)`, and
no data. When it requests a tool, ai-assistant-service:
1. checks that the `account_id` is in the caller's own account list (fetched with the caller's JWT; ADMIN
   gets no exception),
2. fetches the statement from transaction-service **with the caller's JWT** (a second, independent ownership
   check),
3. returns only date, direction, amount, balance after, masked counterparty and masked description.

A denied call returns `ACCESS_DENIED` to the model, is logged, and makes the response status `refused`.

## 5. Security summary
* Passwords hashed with PBKDF2-SHA256 (210k iterations). JWTs signed with HS256; the secret comes from `.env`.
* Roles: CUSTOMER (own data only; 403 otherwise) and ADMIN (documents, ingestion, audit, KYC).
* Secrets live only in `.env` (git-ignored); `.env.example` has placeholders. Azure keys are passed only to
  the services that need them (document-service: storage; ai-assistant-service: OpenAI).
* Containers run as a non-root user; host ports are bound to `127.0.0.1` only.

## 6. Deployment
`docker-compose.yml` starts 16 containers: 8 services, 6 PostgreSQL databases, RabbitMQ and Qdrant. Each
has a health check, and `depends_on: condition: service_healthy` gives the startup order
(DB → service → gateway). `docker compose up -d --build --wait` returns once everything is healthy.

### Moving to a managed environment (viva)
| Area | Docker Compose (now) | Managed (e.g. Azure Container Apps / AKS) |
|---|---|---|
| Secrets | `.env` file | Azure Key Vault + managed identity (no keys at all for OpenAI and Blob, using Entra ID RBAC) |
| Databases | Postgres containers | Azure Database for PostgreSQL Flexible Server, one per service, with backups and HA |
| Messaging | RabbitMQ container | Azure Service Bus (topics/subscriptions, DLQ) |
| Vector DB | Qdrant container | Qdrant Cloud or Azure AI Search |
| Gateway | FastAPI gateway | Azure API Management (JWT validation, rate limits, quotas) |
| Scaling | single replica | horizontal autoscaling per service (KEDA on queue length for notification-service); rate limiter and token cache move to Redis |
| Monitoring | JSON logs with correlation IDs | Azure Monitor / Application Insights with OpenTelemetry traces (correlation ID becomes trace ID), dashboards on token usage and cost, alerts on `blocked_prompt_injection` spikes |
