"""All AI settings come from environment variables (see .env.example). No secrets in code."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _f(name: str, default: str) -> float:
    return float(os.getenv(name, default))


def _i(name: str, default: str) -> int:
    return int(os.getenv(name, default))


@dataclass
class Settings:
    # Azure OpenAI
    endpoint: str = field(default_factory=lambda: os.getenv("AZURE_OPENAI_ENDPOINT", ""))
    api_key: str = field(default_factory=lambda: os.getenv("AZURE_OPENAI_API_KEY", ""))
    api_version: str = field(default_factory=lambda: os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21"))
    chat_deployment: str = field(default_factory=lambda: os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT", ""))
    embedding_deployment: str = field(default_factory=lambda: os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", ""))
    # optional: embeddings from a second Azure OpenAI resource (e.g. another region with free quota)
    embedding_endpoint: str = field(default_factory=lambda: os.getenv("AZURE_OPENAI_EMBEDDING_ENDPOINT", ""))
    embedding_api_key: str = field(default_factory=lambda: os.getenv("AZURE_OPENAI_EMBEDDING_API_KEY", ""))
    llm_timeout: float = field(default_factory=lambda: _f("LLM_TIMEOUT_SECONDS", "30"))
    llm_max_retries: int = field(default_factory=lambda: _i("LLM_MAX_RETRIES", "3"))

    # RAG
    chunk_size: int = field(default_factory=lambda: _i("CHUNK_SIZE_TOKENS", "600"))
    chunk_overlap: int = field(default_factory=lambda: _i("CHUNK_OVERLAP_TOKENS", "80"))
    top_k: int = field(default_factory=lambda: _i("TOP_K", "4"))
    similarity_threshold: float = field(default_factory=lambda: _f("SIMILARITY_THRESHOLD", "0.36"))
    max_context_tokens: int = field(default_factory=lambda: _i("MAX_CONTEXT_TOKENS", "3000"))
    collection: str = field(default_factory=lambda: os.getenv("QDRANT_COLLECTION", "bank_docs"))
    qdrant_url: str = field(default_factory=lambda: os.getenv("QDRANT_URL", "http://qdrant:6333"))

    # Generation
    temperature: float = field(default_factory=lambda: _f("TEMPERATURE", "0.2"))
    top_p: float = field(default_factory=lambda: _f("TOP_P", "1.0"))
    max_output_tokens: int = field(default_factory=lambda: _i("MAX_OUTPUT_TOKENS", "500"))
    max_input_chars: int = field(default_factory=lambda: _i("MAX_INPUT_CHARS", "2000"))
    max_input_tokens: int = field(default_factory=lambda: _i("MAX_INPUT_TOKENS", "512"))
    prompt_rag_version: str = field(default_factory=lambda: os.getenv("PROMPT_RAG_VERSION", "v2"))
    prompt_txn_version: str = field(default_factory=lambda: os.getenv("PROMPT_TXN_VERSION", "v1"))
    prompts_dir: Path = field(default_factory=lambda: Path(os.getenv("PROMPTS_DIR", "/app/prompts")))
    tokenizer: str = field(default_factory=lambda: os.getenv("TOKENIZER_ENCODING", "o200k_base"))

    # Governance
    ai_rate_limit_per_minute: int = field(default_factory=lambda: _i("AI_RATE_LIMIT_PER_MINUTE", "10"))
    price_input_per_1m: float = field(default_factory=lambda: _f("PRICE_INPUT_PER_1M", "0.15"))
    price_output_per_1m: float = field(default_factory=lambda: _f("PRICE_OUTPUT_PER_1M", "0.60"))
    price_embedding_per_1m: float = field(default_factory=lambda: _f("PRICE_EMBEDDING_PER_1M", "0.02"))

    # Other services
    document_service_url: str = field(default_factory=lambda: os.getenv("DOCUMENT_SERVICE_URL",
                                                                        "http://document-service:8000"))
    account_service_url: str = field(default_factory=lambda: os.getenv("ACCOUNT_SERVICE_URL",
                                                                       "http://account-service:8000"))
    transaction_service_url: str = field(default_factory=lambda: os.getenv("TRANSACTION_SERVICE_URL",
                                                                           "http://transaction-service:8000"))

    @property
    def embed_endpoint(self) -> str:
        return self.embedding_endpoint if self.embedding_endpoint and "<" not in self.embedding_endpoint else self.endpoint

    @property
    def embed_api_key(self) -> str:
        return self.embedding_api_key if self.embedding_api_key and "<" not in self.embedding_api_key else self.api_key

    @property
    def chat_configured(self) -> bool:
        return all(v and "<" not in v for v in (self.endpoint, self.api_key, self.chat_deployment))

    @property
    def embedding_configured(self) -> bool:
        return all(v and "<" not in v for v in (self.embed_endpoint, self.embed_api_key, self.embedding_deployment))

    @property
    def azure_configured(self) -> bool:
        return self.chat_configured and self.embedding_configured

    def cost_usd(self, prompt_tokens: int, completion_tokens: int, embedding_tokens: int = 0) -> float:
        return round(prompt_tokens * self.price_input_per_1m / 1e6
                     + completion_tokens * self.price_output_per_1m / 1e6
                     + embedding_tokens * self.price_embedding_per_1m / 1e6, 8)

    def public_view(self) -> dict:
        """Effective configuration without secrets (GET /ai/config)."""
        return {
            "chat_deployment": self.chat_deployment, "embedding_deployment": self.embedding_deployment,
            "embedding_uses_separate_resource": self.embed_endpoint != self.endpoint,
            "api_version": self.api_version, "chunk_size_tokens": self.chunk_size,
            "chunk_overlap_tokens": self.chunk_overlap, "top_k": self.top_k,
            "similarity_threshold": self.similarity_threshold, "max_context_tokens": self.max_context_tokens,
            "temperature": self.temperature, "top_p": self.top_p, "max_output_tokens": self.max_output_tokens,
            "max_input_chars": self.max_input_chars, "max_input_tokens": self.max_input_tokens,
            "prompt_rag_version": self.prompt_rag_version, "prompt_txn_version": self.prompt_txn_version,
            "collection": self.collection, "ai_rate_limit_per_minute": self.ai_rate_limit_per_minute,
            "llm_timeout_seconds": self.llm_timeout, "llm_max_retries": self.llm_max_retries,
            "pricing_usd_per_1m": {"input": self.price_input_per_1m, "output": self.price_output_per_1m,
                                   "embedding": self.price_embedding_per_1m},
        }


settings = Settings()
