"""
FR-2: Schema pruning + FR-3: Few-shot retrieval.

Schema pruning (FR-2): uses an LLM table-selection step rather than embedding
similarity. Rationale (judgment call, flagged per PRD FR-2's "embedding
similarity OR LLM table-selection" either/or): Chinook/Spider schemas are
small enough (5-30 tables) that an LLM can reliably pick relevant tables from
a short table-name + column list in one call, with no separate embedding
index to build/maintain per database. This keeps C2 in the eval cleanly
separated from C3 (few-shot), which DOES use embeddings below -- so the
ablation still demonstrates both techniques from the PRD's tech stack.

Few-shot retrieval (FR-3): embedding similarity over a store of (question,
SQL) pairs, using cosine similarity computed locally (no vector DB needed at
this scale).

NOTE on eval (Risk/Mitigation table, section 13): the fewshot store used
during Spider evaluation MUST be built from Spider's train split only, never
dev -- otherwise C3/C4 numbers are inflated by leakage. data/fewshot_examples.json
is the *demo* store for the Chinook UI; evaluate.py builds a separate
train-split store for benchmark runs (see evaluate.py).
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from config import CONFIG
from llm_client import chat_complete, embed
from schema import DatabaseSchema


# ---------- FR-2: Schema pruning ----------

_TABLE_SELECTION_SYSTEM_PROMPT = """You are a database schema analyst. Given a list of \
tables (with their columns) and a natural-language question, identify which tables are \
needed to answer the question.

Respond with ONLY a comma-separated list of table names, nothing else. Include every \
table that might be needed for joins, even if the question doesn't mention it by name \
(e.g. a junction/bridge table connecting two tables you do need)."""


def _table_summary(schema: DatabaseSchema) -> str:
    lines = []
    for table in schema.tables.values():
        cols = ", ".join(table.column_names())
        lines.append(f"{table.name}({cols})")
    return "\n".join(lines)


def prune_schema(question: str, schema: DatabaseSchema, min_tables: int | None = None) -> tuple[DatabaseSchema, list[str]]:
    """Returns (pruned_schema, warnings). Falls back to the full schema (FR-2's
    documented fallback behavior) if the LLM selects too few tables to be
    trustworthy, or if parsing its response fails."""
    min_tables = CONFIG.schema_prune_min_tables if min_tables is None else min_tables
    warnings: list[str] = []

    user_prompt = f"Tables:\n{_table_summary(schema)}\n\nQuestion: {question}"
    try:
        raw = chat_complete(_TABLE_SELECTION_SYSTEM_PROMPT, user_prompt)
        selected = [t.strip() for t in raw.split(",") if t.strip()]
    except Exception as e:
        warnings.append(f"Schema pruning LLM call failed ({e}); using full schema.")
        return schema, warnings

    valid_names = {t.lower(): t for t in schema.table_names()}
    matched = [valid_names[t.lower()] for t in selected if t.lower() in valid_names]

    if len(matched) < min_tables:
        warnings.append(
            f"Schema pruning returned only {len(matched)} valid table(s) "
            f"(< min_tables={min_tables}); falling back to full schema."
        )
        return schema, warnings

    return schema.prune(matched), warnings


# ---------- FR-3: Few-shot retrieval ----------

@dataclass
class FewShotExample:
    question: str
    sql: str


class FewShotStore:
    """In-memory embedding index over (question, SQL) pairs. Rebuilds
    embeddings once per process (NFR cost control) rather than per query."""

    def __init__(self, examples: list[FewShotExample]):
        self.examples = examples
        self._embeddings: np.ndarray | None = None

    @classmethod
    def from_json(cls, path: str) -> "FewShotStore":
        with open(path) as f:
            raw = json.load(f)
        return cls([FewShotExample(question=r["question"], sql=r["sql"]) for r in raw])

    def _ensure_embeddings(self) -> None:
        if self._embeddings is not None:
            return
        if not self.examples:
            self._embeddings = np.zeros((0, 1))
            return
        vectors = embed([ex.question for ex in self.examples])
        self._embeddings = np.array(vectors, dtype=np.float32)

    def top_k(self, question: str, k: int | None = None) -> list[FewShotExample]:
        k = CONFIG.few_shot_k if k is None else k
        if not self.examples:
            return []
        self._ensure_embeddings()
        q_vec = np.array(embed([question])[0], dtype=np.float32)

        norms = np.linalg.norm(self._embeddings, axis=1) * np.linalg.norm(q_vec)
        norms[norms == 0] = 1e-8
        sims = (self._embeddings @ q_vec) / norms

        top_idx = np.argsort(-sims)[:k]
        return [self.examples[i] for i in top_idx]


def format_examples_for_prompt(examples: list[FewShotExample]) -> str:
    if not examples:
        return ""
    blocks = [f"Q: {ex.question}\nSQL: {ex.sql}" for ex in examples]
    return "\n\n".join(blocks)
