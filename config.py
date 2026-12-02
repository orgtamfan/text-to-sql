"""
Central configuration, loaded from environment variables (see .env.example).

Design note (PRD NFR: Reproducibility): every knob that affects generation
quality or evaluation results lives here and is logged at the start of every
run / eval, so results can always be traced back to the exact config that
produced them. API keys are intentionally NOT stored on Config so safe logging
via `CONFIG.as_dict()` never exposes secrets.
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from dotenv import load_dotenv

# Respect explicit system/process environment variables; fall back to .env.
load_dotenv(override=False)

SUPPORTED_PROVIDERS = ("ollama", "gemini", "openai")
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434/v1"

PROVIDER_DEFAULTS: dict[str, dict[str, str]] = {
    "openai": {
        "generation_model": "gpt-4o-mini",
        "embedding_model": "text-embedding-3-small",
    },
    "gemini": {
        "generation_model": "gemini-3.8-flash",
        "embedding_model": "gemini-embedding-001",
    },
    "ollama": {
        "generation_model": "qwen2.5-coder:7b",
        "embedding_model": "local",
    },
}


class ConfigValidationError(RuntimeError):
    """Raised when provider configuration, credentials, or numeric settings are invalid."""


def resolve_provider(raw_provider: str | None = None) -> str:
    """Resolve provider; auto prefers explicit Ollama URL, Gemini key, then OpenAI key."""
    provider = (raw_provider if raw_provider is not None else os.getenv("LLM_PROVIDER", "auto")).strip().lower()
    if provider and provider != "auto":
        return provider
    ollama_url = os.getenv("OLLAMA_BASE_URL", "").strip().rstrip("/").lower()
    if ollama_url and ollama_url != DEFAULT_OLLAMA_BASE_URL.rstrip("/"):
        return "ollama"
    if os.getenv("GEMINI_API_KEY"):
        return "gemini"
    if os.getenv("OPENAI_API_KEY"):
        return "openai"
    # Retain a useful default provider so validate_config can emit its key setup hint.
    return "openai"


def _provider_models(provider: str) -> tuple[str, str]:
    defaults = PROVIDER_DEFAULTS.get(provider, PROVIDER_DEFAULTS["openai"])
    prefix = provider.upper()
    gen_model = (
        os.getenv(f"{prefix}_GENERATION_MODEL")
        or os.getenv("GENERATION_MODEL")
        or defaults["generation_model"]
    ).strip()
    emb_model = (
        os.getenv(f"{prefix}_EMBEDDING_MODEL")
        or os.getenv("EMBEDDING_MODEL")
        or defaults["embedding_model"]
    ).strip()
    return gen_model, emb_model


@dataclass(frozen=True)
class Config:
    # --- LLM ---
    llm_provider: str
    generation_model: str
    embedding_model: str
    ollama_base_url: str = "http://localhost:11434/v1"
    temperature: float = 0.0  # NFR: deterministic outputs for reproducible eval

    # --- Paths ---
    db_path: str = "data/chinook.sqlite"
    fewshot_store_path: str = "data/fewshot_examples.json"
    log_path: str = "logs/run_log.jsonl"

    # --- Agent behavior ---
    max_retries: int = 3          # FR-7
    row_limit: int = 100          # FR-5
    query_timeout_seconds: int = 10  # FR-6
    schema_prune_min_tables: int = 2  # FR-2 fallback
    few_shot_k: int = 3           # FR-3

    @classmethod
    def from_env(cls) -> "Config":
        provider = resolve_provider()
        gen_model, emb_model = _provider_models(provider)
        return cls(
            llm_provider=provider,
            generation_model=gen_model,
            embedding_model=emb_model,
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL).strip(),
            temperature=float(os.getenv("TEMPERATURE", "0.0")),
            db_path=os.getenv("DB_PATH", "data/chinook.sqlite"),
            fewshot_store_path=os.getenv("FEWSHOT_STORE_PATH", "data/fewshot_examples.json"),
            log_path=os.getenv("LOG_PATH", "logs/run_log.jsonl"),
            max_retries=int(os.getenv("MAX_RETRIES", "3")),
            row_limit=int(os.getenv("ROW_LIMIT", "100")),
            query_timeout_seconds=int(os.getenv("QUERY_TIMEOUT_SECONDS", "10")),
            schema_prune_min_tables=int(os.getenv("SCHEMA_PRUNE_MIN_TABLES", "2")),
            few_shot_k=int(os.getenv("FEW_SHOT_K", "3")),
        )

    def as_dict(self) -> dict:
        return asdict(self)


def validate_config(cfg: Config | None = None, require_credentials: bool = True) -> Config:
    """Validate configuration values, provider selection, model compatibility, and credentials."""
    cfg = cfg or CONFIG
    provider = cfg.llm_provider.lower()
    if provider not in SUPPORTED_PROVIDERS:
        raise ConfigValidationError(
            f"Unsupported LLM_PROVIDER '{cfg.llm_provider}'. "
            f"Choose one of: {', '.join(SUPPORTED_PROVIDERS)} (or 'auto')."
        )

    if not cfg.generation_model:
        raise ConfigValidationError(f"Generation model cannot be empty for provider '{provider}'.")
    if not cfg.embedding_model:
        raise ConfigValidationError(f"Embedding model cannot be empty for provider '{provider}'.")

    gen_lower = cfg.generation_model.lower()
    emb_lower = cfg.embedding_model.lower()

    if provider == "openai":
        if gen_lower.startswith("gemini-"):
            raise ConfigValidationError(
                f"Model '{cfg.generation_model}' is a Gemini model, which cannot be used with LLM_PROVIDER=openai. "
                f"Set OPENAI_GENERATION_MODEL=gpt-4o-mini or switch LLM_PROVIDER=gemini."
            )
        if emb_lower.startswith("gemini-"):
            raise ConfigValidationError(
                f"Embedding model '{cfg.embedding_model}' is a Gemini model, incompatible with LLM_PROVIDER=openai."
            )
        if require_credentials and not os.getenv("OPENAI_API_KEY"):
            raise ConfigValidationError(
                "OPENAI_API_KEY is not set for LLM_PROVIDER=openai. Set OPENAI_API_KEY, switch to "
                "LLM_PROVIDER=gemini and set GEMINI_API_KEY, or use LLM_PROVIDER=ollama with a running server."
            )
    elif provider == "gemini":
        if gen_lower.startswith(("gpt-", "o1-", "o3-", "o4-")):
            raise ConfigValidationError(
                f"Model '{cfg.generation_model}' is an OpenAI model, which cannot be used with LLM_PROVIDER=gemini. "
                f"Set GEMINI_GENERATION_MODEL=gemini-3.8-flash or switch LLM_PROVIDER=openai."
            )
        if emb_lower.startswith("text-embedding-3"):
            raise ConfigValidationError(
                f"Embedding model '{cfg.embedding_model}' is an OpenAI model, incompatible with LLM_PROVIDER=gemini."
            )
        if require_credentials and not os.getenv("GEMINI_API_KEY"):
            raise ConfigValidationError(
                "GEMINI_API_KEY is not set for LLM_PROVIDER=gemini. Copy .env.example to .env and set GEMINI_API_KEY."
            )
    elif provider == "ollama":
        if gen_lower.startswith(("gemini-", "gpt-")):
            raise ConfigValidationError(
                f"Cloud model '{cfg.generation_model}' cannot be used with LLM_PROVIDER=ollama. "
                f"Set OLLAMA_GENERATION_MODEL=qwen2.5-coder:7b (or another pulled Ollama model)."
            )
        if require_credentials and not cfg.ollama_base_url:
            raise ConfigValidationError("OLLAMA_BASE_URL cannot be empty when LLM_PROVIDER=ollama.")

    if cfg.max_retries < 0:
        raise ConfigValidationError(f"MAX_RETRIES must be >= 0, got {cfg.max_retries}.")
    if cfg.row_limit <= 0:
        raise ConfigValidationError(f"ROW_LIMIT must be > 0, got {cfg.row_limit}.")
    if cfg.query_timeout_seconds <= 0:
        raise ConfigValidationError(f"QUERY_TIMEOUT_SECONDS must be > 0, got {cfg.query_timeout_seconds}.")
    if cfg.few_shot_k < 0:
        raise ConfigValidationError(f"FEW_SHOT_K must be >= 0, got {cfg.few_shot_k}.")

    return cfg


CONFIG = Config.from_env()
