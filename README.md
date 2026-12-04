# NovaHarbor Bank: AI-Enabled Banking on Microservices

EY AI Training, **Assessment 2 capstone**. A retail-banking prototype built as 8 microservices, with
**Harbor Assist**, a guarded Generative AI assistant on Azure OpenAI that:

* answers product, fee and policy questions from bank documents stored in **Azure Blob Storage** (RAG, with
  page-level citations), and
* explains a customer's **own** recent transactions through **function calling**.

Everything runs locally with **one command** (Docker Compose). Azure is used only for Azure OpenAI and Blob
Storage.

```
api-gateway · auth · customer · account · transaction · notification · document · ai-assistant
+ 6 × PostgreSQL (one per service) · RabbitMQ · Qdrant
```

| Document | Content |
|---|---|
| [docs/architecture.md](docs/architecture.md) | Service diagram, data ownership, event flow, AI flows (D2) |
| [docs/01-use-cases.md](docs/01-use-cases.md) | Use cases, value and risk, what the AI must not do |
| [docs/02-llm-fundamentals.md](docs/02-llm-fundamentals.md) | Tokens, context window, parameters, cost per 1,000 questions |
| [docs/03-prompt-engineering.md](docs/03-prompt-engineering.md) | Prompt templates, JSON contract, function calling, error handling |
| [docs/04-rag.md](docs/04-rag.md) | Ingestion and query pipeline, RAG evidence |
| [docs/05-experiments.md](docs/05-experiments.md) | E0–E5 experiment log and final configuration (D7) |
| [docs/06-governance.md](docs/06-governance.md) | Responsible AI note, guardrails (D8) |
| [docs/demo-script.md](docs/demo-script.md) | Live demo, step by step (D9) |
| [postman/](postman/NovaHarbor.postman_collection.json) | Postman collection: 55 requests (D3) |

---

## 1. Prerequisites

| Tool | Version |
|---|---|
| Docker Desktop (with Compose v2) | 4.30+ / Compose 2.24+ |
| Python (only for the helper scripts; standard library only) | 3.9+ |
| An Azure subscription with access to Azure OpenAI | — |
| Free local ports | `8088` (gateway/UI), `6333` (Qdrant dashboard), `15672` (RabbitMQ UI); all configurable in `.env` |

## 2. Azure setup (one time)

### 2.1 Azure OpenAI: two deployments
Portal: **Azure AI Foundry → your Azure OpenAI resource → Deployments → Deploy model**:

| Purpose | Model (recommended) | Deployment name (example) |
|---|---|---|
| Chat | `gpt-4o-mini` | `gpt-4o-mini` |
| Embeddings | `text-embedding-3-small` | `text-embedding-3-small` |

Or with the Azure CLI:
```bash
az group create -n rg-novaharbor -l eastus
az cognitiveservices account create -n <aoai-name> -g rg-novaharbor -l eastus --kind OpenAI --sku S0 --custom-domain <aoai-name>
az cognitiveservices account deployment create -n <aoai-name> -g rg-novaharbor --deployment-name gpt-4o-mini \
   --model-name gpt-4o-mini --model-version "2024-07-18" --model-format OpenAI --sku-name GlobalStandard --sku-capacity 30
az cognitiveservices account deployment create -n <aoai-name> -g rg-novaharbor --deployment-name text-embedding-3-small \
   --model-name text-embedding-3-small --model-version "1" --model-format OpenAI --sku-name Standard --sku-capacity 30
az cognitiveservices account show -n <aoai-name> -g rg-novaharbor --query properties.endpoint -o tsv   # -> AZURE_OPENAI_ENDPOINT
az cognitiveservices account keys list -n <aoai-name> -g rg-novaharbor --query key1 -o tsv           # -> AZURE_OPENAI_API_KEY
```

### 2.2 Azure Blob Storage: container `bank-policies`
```bash
az storage account create -n <storageacct> -g rg-novaharbor -l eastus --sku Standard_LRS --min-tls-version TLS1_2
az storage container create --account-name <storageacct> -n bank-policies --auth-mode login
az storage account show-connection-string -n <storageacct> -g rg-novaharbor -o tsv   # -> AZURE_STORAGE_CONNECTION_STRING
```
(document-service also creates the container automatically if it does not exist.)

## 3. Configure

```bash
cp .env.example .env            # PowerShell: Copy-Item .env.example .env
```
Fill in every `<...>` value in `.env`: the Azure values above, and long random strings for
`JWT_SECRET`, `INTERNAL_API_KEY`, `POSTGRES_PASSWORD`, `RABBITMQ_PASSWORD` and `ADMIN_PASSWORD`.
`.env` is git-ignored. **Never commit it.**

## 4. Start the whole system (one command)

```bash
docker compose up -d --build --wait
```
`--wait` returns when all containers are healthy (first build: about 3–5 minutes).

* Web app: **http://localhost:8088/**. It opens on the sign-in page; new customers use **Create an account**.
  Customers get Dashboard, Accounts, Payments, Statement, Harbor Assist (AI chat), Notifications and My profile.
  The `admin` user (password `ADMIN_PASSWORD` from `.env`) gets Overview, Customers & KYC, Policy documents (Azure Blob),
  AI knowledge base (ingestion), AI usage & cost, AI audit log and System health.
* Aggregated health: http://localhost:8088/health/all
* Qdrant dashboard: http://localhost:6333/dashboard · RabbitMQ UI: http://localhost:15672 (user `bank`, password from `.env`)
* API reference: the Postman collection in `postman/`

Stop with `docker compose down` (add `-v` to wipe all data and start from a clean state).

## 5. Load the bank documents and build the vector index

```bash
python scripts/upload_docs.py --ingest
```
This uploads the 5 policy documents in `sample-docs/` **through document-service** into the Blob container
`bank-policies`, then calls `POST /ai/ingest` (read → extract → chunk → embed → Qdrant). Running it again
shows every document as `unchanged` (no duplicate chunks).

## 6. Smoke tests

```bash
python scripts/smoke_test.py          # core banking B1–B7 (32 checks)
python scripts/smoke_test.py --ai     # + AI assistant checks (needs step 5)
python scripts/guardrail_tests.py     # guardrail suite -> docs/evidence/guardrail-test-results.md
docker compose exec ai-assistant-service python -m pytest -q tests   # 85+ unit tests (no Azure calls)
```

## 7. Experiments (E0–E5)

```bash
docker compose --profile tools run --rm eval-runner                                   # all experiments
docker compose --profile tools run --rm eval-runner python eval/run_experiments.py --exp E0   # one experiment
```
Results go to `eval/results/` (`*_details.csv`, `*_summary.json`, `experiment_log.csv`); analysis is in
[docs/05-experiments.md](docs/05-experiments.md).

## 8. Repository structure

```
docker-compose.yml   .env.example   README.md
libs/bank_common/            shared technical helpers (logging, correlation ID, errors, JWT, HTTP, events)
services/
  api-gateway/  auth-service/  customer-service/  account-service/
  transaction-service/  notification-service/  document-service/  ai-assistant-service/
prompts/                     versioned prompt templates (rag_answer v0/v1/v2, txn_explain, model_only, eval_judge)
sample-docs/                 bank policy documents (PDF/DOCX/TXT) + source text; demo/ = document for the live upload
eval/                        evaluation set, experiment runner, results
docs/                        01..06, architecture, demo script, evidence
postman/                     Postman collection
scripts/                     smoke test, guardrail tests, document upload, sample-doc generator
```

## 9. Configuration reference

All configuration is through environment variables (see `.env.example`). The most important AI settings:

| Variable | Default | Meaning |
|---|---|---|
| `CHUNK_SIZE_TOKENS` / `CHUNK_OVERLAP_TOKENS` | 600 / 80 | Chunking (E3) |
| `TOP_K` | 4 | Chunks retrieved (E4) |
| `SIMILARITY_THRESHOLD` | 0.40 | Minimum cosine similarity, else "not found" (E0) |
| `TEMPERATURE` / `TOP_P` / `MAX_OUTPUT_TOKENS` | 0.2 / 1.0 / 500 | Policy-answer generation (E2) |
| `MAX_INPUT_CHARS` | 2000 | Longer questions are rejected with 413 |
| `PROMPT_RAG_VERSION` | v2 | Active `prompts/rag_answer/<v>.yaml` (E1) |
| `AI_RATE_LIMIT_PER_MINUTE` | 10 | Per-user AI rate limit |
| `PRICE_*_PER_1M` | gpt-4o-mini prices | Used for cost estimates |

## 10. Troubleshooting

| Symptom | Fix |
|---|---|
| `port is already allocated` | Change `GATEWAY_PORT` / `QDRANT_PORT` / `RABBITMQ_UI_PORT` in `.env` |
| `document` shows DOWN in `/health/all` | `AZURE_STORAGE_CONNECTION_STRING` missing or wrong |
| AI returns `503 AI_NOT_CONFIGURED` / `AI_CONFIG_ERROR` | Check `AZURE_OPENAI_*` values and deployment names, then `docker compose up -d ai-assistant-service` |
| Every question returns "not found" | Run ingestion (step 5); check `SIMILARITY_THRESHOLD` against experiment E0 |
| `required variable ... is missing` | A value in `.env` is still empty |
