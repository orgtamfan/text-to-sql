"""
FR-1: Schema extraction.

Extracts tables, columns, types, primary keys and foreign keys from a SQLite
database and serializes them into a compact, prompt-friendly format.

The serialized format follows the "CREATE TABLE" style that text-to-SQL
literature (and Spider baselines) shows works well for LLMs: it mirrors DDL,
which the model has seen a lot of in training, rather than inventing a bespoke
JSON schema format.
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Optional


@dataclass
class ColumnInfo:
    name: str
    type: str
    is_primary_key: bool = False
    is_foreign_key: bool = False
    references: Optional[str] = None  # "OtherTable.column" if FK


@dataclass
class TableInfo:
    name: str
    columns: list[ColumnInfo] = field(default_factory=list)

    def column_names(self) -> list[str]:
        return [c.name for c in self.columns]


@dataclass
class DatabaseSchema:
    tables: dict[str, TableInfo]

    def table_names(self) -> list[str]:
        return list(self.tables.keys())

    def prune(self, table_names: list[str]) -> "DatabaseSchema":
        """Return a new schema containing only the given tables (case-insensitive match)."""
        wanted = {t.lower() for t in table_names}
        kept = {
            name: info
            for name, info in self.tables.items()
            if name.lower() in wanted
        }
        return DatabaseSchema(tables=kept)

    def to_prompt_string(self) -> str:
        """Serialize as CREATE-TABLE-like DDL, compact enough for prompting."""
        chunks = []
        for table in self.tables.values():
            col_lines = []
            for col in table.columns:
                pieces = [f"  {col.name} {col.type}"]
                if col.is_primary_key:
                    pieces.append("PRIMARY KEY")
                if col.is_foreign_key and col.references:
                    pieces.append(f"REFERENCES {col.references}")
                col_lines.append(" ".join(pieces))
            chunks.append(f"CREATE TABLE {table.name} (\n" + ",\n".join(col_lines) + "\n);")
        return "\n\n".join(chunks)

    def all_column_refs(self) -> set[str]:
        """Return the set of 'table.column' strings that exist in this schema,
        used by validator.py for best-effort existence checking (FR-5)."""
        refs = set()
        for table in self.tables.values():
            for col in table.columns:
                refs.add(f"{table.name.lower()}.{col.name.lower()}")
        return refs


def extract_schema(db_path: str) -> DatabaseSchema:
    """FR-1: pull tables/columns/types/PK/FK straight from sqlite_master + pragmas."""
    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")
        table_names = [row[0] for row in cur.fetchall()]

        tables: dict[str, TableInfo] = {}
        for tname in table_names:
            quoted_tname = tname.replace('"', '""')
            cur.execute(f'PRAGMA table_info("{quoted_tname}")')
            col_rows = cur.fetchall()  # cid, name, type, notnull, dflt_value, pk

            cur.execute(f'PRAGMA foreign_key_list("{quoted_tname}")')
            fk_rows = cur.fetchall()  # id, seq, table, from, to, on_update, on_delete, match
            fk_map = {row[3]: f"{row[2]}.{row[4]}" for row in fk_rows}

            columns = []
            for row in col_rows:
                _, col_name, col_type, _, _, pk_flag = row
                columns.append(
                    ColumnInfo(
                        name=col_name,
                        type=col_type or "TEXT",
                        is_primary_key=bool(pk_flag),
                        is_foreign_key=col_name in fk_map,
                        references=fk_map.get(col_name),
                    )
                )
            tables[tname] = TableInfo(name=tname, columns=columns)

        return DatabaseSchema(tables=tables)
    finally:
        conn.close()


@lru_cache(maxsize=4)
def get_cached_schema(db_path: str) -> DatabaseSchema:
    """Schema extraction is cheap but not free; cache per DB path (NFR: observability/cost)."""
    return extract_schema(db_path)


if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "data/chinook.sqlite"
    schema = extract_schema(path)
    print(schema.to_prompt_string())
    print(f"\n-- {len(schema.tables)} tables extracted")
