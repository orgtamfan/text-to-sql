"""
Central configuration, loaded from environment variables (see .env.example).

Design note (PRD NFR: Reproducibility): every knob that affects generation
quality or evaluation results lives here and is logged at the start of every
run / eval, so results can always be traced back to the exact config that
produced them.
"""
import os
from dataclasses import dataclass, asdict
from dotenv import load_dotenv

load_dotenv(override=True)


@dataclass(frozen=True)
class Config:
    # --- LLM ---
    generation_model: str = os.getenv("GENERATION_MODEL", "gpt-4o-mini")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    temperature: float = 0.0  # NFR: deterministic outputs for reproducible eval

    # --- Paths ---
    db_path: str = os.getenv("DB_PATH", "data/chinook.sqlite")
    fewshot_store_path: str = os.getenv("FEWSHOT_STORE_PATH", "data/fewshot_examples.json")
    log_path: str = os.getenv("LOG_PATH", "logs/run_log.jsonl")

    # --- Agent behavior ---
    max_retries: int = int(os.getenv("MAX_RETRIES", "3"))          # FR-7
    row_limit: int = int(os.getenv("ROW_LIMIT", "100"))            # FR-5
    query_timeout_seconds: int = int(os.getenv("QUERY_TIMEOUT_SECONDS", "10"))  # FR-6
    schema_prune_min_tables: int = int(os.getenv("SCHEMA_PRUNE_MIN_TABLES", "2"))  # FR-2 fallback
    few_shot_k: int = int(os.getenv("FEW_SHOT_K", "3"))            # FR-3

    def as_dict(self) -> dict:
        return asdict(self)


CONFIG = Config()
