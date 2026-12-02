"""
FR-5: SQL validation.

- Parse with sqlglot.
- Reject anything that is not a single SELECT statement (this is THE safety
  guardrail from G4 / NFR "Safety": no DML/DDL ever reaches the DB connection,
  regardless of what the LLM returns).
- Enforce a row LIMIT if the query doesn't already have one.
- Best-effort check that referenced tables/columns exist in the schema,
  using sqlglot's own column/table resolution rather than a second LLM call
  (free correctness check, no extra tokens/latency).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp

from schema import DatabaseSchema

READ_ONLY_KEYWORDS_FORBIDDEN = {
    "insert", "update", "delete", "drop", "alter", "create",
    "truncate", "replace", "attach", "detach", "pragma", "vacuum",
    "reindex", "grant", "revoke",
}


@dataclass
class ValidationResult:
    is_valid: bool
    sql: str  # possibly rewritten (e.g. LIMIT appended)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _looks_like_single_statement(sql: str) -> tuple[bool, str]:
    """Reject stacked/multi-statements (a classic injection vector even for
    'SELECT ...; DROP TABLE ...' style payloads)."""
    stripped = sql.strip().rstrip(";")
    if ";" in stripped:
        return False, "Multiple SQL statements are not allowed."
    return True, stripped


def validate_sql(
    sql: str,
    schema: DatabaseSchema,
    row_limit: int = 100,
    dialect: str = "sqlite",
) -> ValidationResult:
    errors: list[str] = []
    warnings: list[str] = []

    ok, cleaned_sql = _looks_like_single_statement(sql)
    if not ok:
        return ValidationResult(is_valid=False, sql=sql, errors=[cleaned_sql])

    # --- Keyword-level guard (belt-and-suspenders in case parsing fails open) ---
    lowered = cleaned_sql.lower()
    for kw in READ_ONLY_KEYWORDS_FORBIDDEN:
        if f" {kw} " in f" {lowered} " or lowered.startswith(kw + " "):
            return ValidationResult(
                is_valid=False, sql=sql,
                errors=[f"Forbidden keyword '{kw}' found; only SELECT statements are allowed."],
            )

    # --- Parse ---
    try:
        parsed = sqlglot.parse_one(cleaned_sql, read=dialect)
    except Exception as e:
        return ValidationResult(is_valid=False, sql=sql, errors=[f"SQL parse error: {e}"])

    # --- SELECT-only check (G4 / NFR Safety) ---
    if not isinstance(parsed, exp.Select):
        return ValidationResult(
            is_valid=False, sql=sql,
            errors=[f"Only SELECT statements are permitted; got {type(parsed).__name__}."],
        )

    # --- Best-effort table/column existence check ---
    valid_table_names = {t.lower() for t in schema.table_names()}
    cte_names = {cte.alias_or_name.lower() for cte in parsed.find_all(exp.CTE) if cte.alias_or_name}
    valid_col_refs = schema.all_column_refs()  # "table.column" lowercase
    all_col_names = {c.split(".")[1] for c in valid_col_refs}
    alias_names = {a.alias.lower() for a in parsed.find_all(exp.Alias) if a.alias}

    referenced_tables = []
    for table_exp in parsed.find_all(exp.Table):
        tname = table_exp.name
        referenced_tables.append(tname)
        if tname.lower() not in valid_table_names and tname.lower() not in cte_names:
            errors.append(f"Referenced table '{tname}' does not exist in the schema.")

    # Column check is intentionally lenient: sqlglot can't always resolve which
    # table a bare column belongs to without a full binder, so we only flag a
    # column name that doesn't exist ANYWHERE in the schema (catches typos/
    # hallucinated columns without false-positiving on valid aliasing/joins).
    for col_exp in parsed.find_all(exp.Column):
        col_name = col_exp.name
        if col_name == "*":
            continue
        if col_name.lower() not in all_col_names and col_name.lower() not in alias_names:
            errors.append(f"Referenced column '{col_name}' does not exist in the schema.")

    if errors:
        return ValidationResult(is_valid=False, sql=sql, errors=errors, warnings=warnings)

    # --- Enforce row limit (FR-5) ---
    final_sql = cleaned_sql
    if parsed.args.get("limit") is None:
        parsed.set("limit", exp.Limit(expression=exp.Literal.number(row_limit)))
        final_sql = parsed.sql(dialect=dialect)
        warnings.append(f"No LIMIT found; appended LIMIT {row_limit}.")

    return ValidationResult(is_valid=True, sql=final_sql, errors=[], warnings=warnings)


if __name__ == "__main__":
    from schema import extract_schema

    s = extract_schema("data/chinook.sqlite")

    tests = [
        "SELECT * FROM Artist",
        "SELECT Name FROM Artist LIMIT 10",
        "DROP TABLE Artist",
        "SELECT * FROM Artist; DROP TABLE Artist;",
        "SELECT NotAColumn FROM Artist",
        "SELECT * FROM NotATable",
        "UPDATE Artist SET Name='x'",
    ]
    for t in tests:
        result = validate_sql(t, s, row_limit=100)
        print(f"\nSQL: {t}")
        print(f"  valid={result.is_valid} errors={result.errors} warnings={result.warnings}")
        if result.is_valid:
            print(f"  final_sql={result.sql}")
