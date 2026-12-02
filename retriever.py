"""
FR-2: Schema pruning + FR-3: Few-shot retrieval.

Schema pruning (FR-2): uses an LLM table-selection step, augmented by
foreign-key graph connectivity so intermediate/junction tables required for
multi-table JOINs are automatically preserved even if omitted by the LLM.

Few-shot retrieval (FR-3): embedding similarity over a store of (question,
SQL) pairs, using cosine similarity computed locally (no vector DB needed at
this scale).
"""
from __future__ import annotations

import json
from collections import defaultdict, deque
from dataclasses import dataclass, field

import numpy as np

from config import CONFIG
from llm_client import chat_complete, embed
from schema import DatabaseSchema


# ---------- FR-2: Schema pruning ----------

_TABLE_SELECTION_SYSTEM_PROMPT = """You are a database schema analyst. Given a list of \
tables (with their columns and foreign-key references) and a natural-language question, \
identify which tables are needed to answer the question.

Respond with ONLY a comma-separated list of table names, nothing else. Include every \
table that might be needed for joins, even if the question doesn't mention it by name \
(e.g. a junction/bridge table connecting two tables you do need)."""


@dataclass
class PruningResult:
    schema: DatabaseSchema
    selected_by_llm: list[str] = field(default_factory=list)
    added_bridge_tables: list[str] = field(default_factory=list)
    fallback_used: bool = False
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _table_summary(schema: DatabaseSchema) -> str:
    lines = []
    for table in schema.tables.values():
        col_parts = []
        for col in table.columns:
            if col.is_foreign_key and col.references:
                col_parts.append(f"{col.name}->{col.references}")
            else:
                col_parts.append(col.name)
        lines.append(f"{table.name}({', '.join(col_parts)})")
    return "\n".join(lines)


def _build_fk_graph(schema: DatabaseSchema) -> dict[str, set[str]]:
    """Build an undirected adjacency map of tables connected by foreign keys."""
    valid = {t.lower(): t for t in schema.table_names()}
    graph: dict[str, set[str]] = defaultdict(set)
    for tname in schema.table_names():
        graph[tname]  # ensure key exists
    for table in schema.tables.values():
        for col in table.columns:
            if col.is_foreign_key and col.references and "." in col.references:
                ref_table_raw = col.references.split(".", 1)[0]
                ref_table = valid.get(ref_table_raw.lower())
                if ref_table and ref_table != table.name:
                    graph[table.name].add(ref_table)
                    graph[ref_table].add(table.name)
    return graph


def _shortest_path(graph: dict[str, set[str]], start: str, goal: str) -> list[str] | None:
    if start == goal:
        return [start]
    queue: deque[list[str]] = deque([[start]])
    visited = {start}
    while queue:
        path = queue.popleft()
        node = path[-1]
        for neighbor in sorted(graph.get(node, ())):
            if neighbor == goal:
                return path + [neighbor]
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append(path + [neighbor])
    return None


def _expand_join_bridges(
    selected: list[str],
    schema: DatabaseSchema,
) -> tuple[list[str], list[str], list[str], bool]:
    """Ensure selected tables can be joined via FK paths; add intermediate bridge tables if needed.

    Returns (expanded_tables, added_bridge_tables, reasons, disconnected_fallback).
    """
    if len(selected) <= 1:
        return selected, [], [], False

    graph = _build_fk_graph(schema)
    expanded = list(dict.fromkeys(selected))
    expanded_set = set(expanded)
    added: list[str] = []
    reasons: list[str] = []

    # Check connectivity among selected tables inside the induced subgraph first.
    def _is_connected(nodes: list[str]) -> bool:
        node_set = set(nodes)
        seen = {nodes[0]}
        q: deque[str] = deque([nodes[0]])
        while q:
            cur = q.popleft()
            for nb in graph.get(cur, ()):
                if nb in node_set and nb not in seen:
                    seen.add(nb)
                    q.append(nb)
        return len(seen) == len(node_set)

    if _is_connected(expanded):
        return expanded, [], [], False

    # Connect disconnected selected tables via shortest FK paths in the full schema.
    anchor = expanded[0]
    for target in expanded[1:]:
        path = _shortest_path(graph, anchor, target)
        if path is None:
            reasons.append(
                f"No foreign-key JOIN path found between '{anchor}' and '{target}'; falling back to full schema."
            )
            return schema.table_names(), [], reasons, True
        for node in path:
            if node not in expanded_set:
                expanded.append(node)
                expanded_set.add(node)
                added.append(node)
                reasons.append(
                    f"Added bridge/junction table '{node}' to connect '{anchor}' and '{target}'."
                )

    return expanded, added, reasons, False


def prune_schema_detailed(
    question: str,
    schema: DatabaseSchema,
    min_tables: int | None = None,
) -> PruningResult:
    """Select relevant tables via LLM, then ensure FK JOIN paths via bridge-table expansion."""
    min_tables = CONFIG.schema_prune_min_tables if min_tables is None else min_tables
    warnings: list[str] = []
    reasons: list[str] = []

    user_prompt = f"Tables:\n{_table_summary(schema)}\n\nQuestion: {question}"
    try:
        raw = chat_complete(_TABLE_SELECTION_SYSTEM_PROMPT, user_prompt)
        selected = [t.strip() for t in raw.split(",") if t.strip()]
    except Exception as e:
        msg = f"Schema pruning LLM call failed ({e}); using full schema."
        return PruningResult(
            schema=schema,
            fallback_used=True,
            reasons=[msg],
            warnings=[msg],
        )

    valid_names = {t.lower(): t for t in schema.table_names()}
    matched = list(dict.fromkeys(valid_names[t.lower()] for t in selected if t.lower() in valid_names))

    if len(matched) < min_tables:
        msg = (
            f"Schema pruning returned only {len(matched)} valid table(s) "
            f"(< min_tables={min_tables}); falling back to full schema."
        )
        return PruningResult(
            schema=schema,
            selected_by_llm=matched,
            fallback_used=True,
            reasons=[msg],
            warnings=[msg],
        )

    reasons.append(f"LLM selected tables: {matched}")
    expanded, added_bridges, bridge_reasons, disconnected_fallback = _expand_join_bridges(matched, schema)
    reasons.extend(bridge_reasons)

    if disconnected_fallback:
        warnings.extend(bridge_reasons)
        return PruningResult(
            schema=schema,
            selected_by_llm=matched,
            fallback_used=True,
            reasons=reasons,
            warnings=warnings,
        )

    if added_bridges:
        warnings.append(f"Added FK bridge table(s): {', '.join(added_bridges)}")

    return PruningResult(
        schema=schema.prune(expanded),
        selected_by_llm=matched,
        added_bridge_tables=added_bridges,
        fallback_used=False,
        reasons=reasons,
        warnings=warnings,
    )


def prune_schema(
    question: str,
    schema: DatabaseSchema,
    min_tables: int | None = None,
) -> tuple[DatabaseSchema, list[str]]:
    """Returns (pruned_schema, warnings) for backward compatibility."""
    res = prune_schema_detailed(question, schema, min_tables=min_tables)
    return res.schema, res.warnings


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
        with open(path, encoding="utf-8") as f:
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
        if not self.examples or k <= 0:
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
