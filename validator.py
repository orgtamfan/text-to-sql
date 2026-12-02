"""
FR-5: SQL validation.

- Parse with sqlglot AST parser (not naive string/semicolon splitting).
- Reject empty inputs, multi-statement inputs, and any AST node other than a
  read-only SELECT (or set operation over SELECTs).
- Enforce a row LIMIT if the query doesn't already have one.
- Best-effort check that referenced tables/columns exist in the schema,
  allowing CTE names and SELECT aliases.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp

from schema import DatabaseSchema

# AST node types that must NEVER appear anywhere in a read-only query.
_FORBIDDEN_AST_NAMES = (
    "Insert",
    "Update",
    "Delete",
    "Drop",
    "Alter",
    "Create",
    "TruncateTable",
    "Merge",
    "Command",
    "Pragma",
    "Attach",
    "Detach",
    "Set",
    "Transaction",
    "Commit",
    "Rollback",
    "Grant",
    "Revoke",
)
FORBIDDEN_AST_TYPES = tuple(
    cls for name in _FORBIDDEN_AST_NAMES if (cls := getattr(exp, name, None)) is not None
)
ALLOWED_ROOT_TYPES = tuple(
    cls
    for name in ("Select", "Union", "Intersect", "Except")
    if (cls := getattr(exp, name, None)) is not None
)


@dataclass
class ValidationResult:
    is_valid: bool
    sql: str  # possibly rewritten (e.g. LIMIT appended)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def validate_sql(
    sql: str,
    schema: DatabaseSchema,
    row_limit: int = 100,
    dialect: str = "sqlite",
) -> ValidationResult:
    errors: list[str] = []
    warnings: list[str] = []

    raw_sql = (sql or "").strip()
    if not raw_sql:
        return ValidationResult(is_valid=False, sql=sql, errors=["Empty SQL statement."])

    # --- AST Parse & statement-count check (handles ';' inside string literals/comments) ---
    try:
        statements = [stmt for stmt in sqlglot.parse(raw_sql, read=dialect) if stmt is not None]
    except Exception as e:
        return ValidationResult(is_valid=False, sql=sql, errors=[f"SQL parse error: {e}"])

    if not statements:
        return ValidationResult(is_valid=False, sql=sql, errors=["Empty SQL statement."])
    if len(statements) > 1:
        return ValidationResult(
            is_valid=False,
            sql=sql,
            errors=["Multiple SQL statements are not allowed."],
        )

    parsed = statements[0]

    # --- SELECT-only check (G4 / NFR Safety) ---
    if not isinstance(parsed, ALLOWED_ROOT_TYPES):
        return ValidationResult(
            is_valid=False,
            sql=sql,
            errors=[f"Only SELECT statements are permitted; got {type(parsed).__name__}."],
        )

    for node in parsed.walk():
        if isinstance(node, FORBIDDEN_AST_TYPES):
            return ValidationResult(
                is_valid=False,
                sql=sql,
                errors=[f"Forbidden SQL operation '{type(node).__name__}' detected; only SELECT is allowed."],
            )

    # --- Best-effort table/column existence check ---
    valid_table_names = {t.lower() for t in schema.table_names()}
    cte_names = {cte.alias_or_name.lower() for cte in parsed.find_all(exp.CTE) if cte.alias_or_name}
    valid_col_refs = schema.all_column_refs()  # "table.column" lowercase
    all_col_names = {c.split(".")[1] for c in valid_col_refs}
    alias_names = {a.alias.lower() for a in parsed.find_all(exp.Alias) if a.alias}

    for table_exp in parsed.find_all(exp.Table):
        tname = table_exp.name
        if not tname:
            continue
        if tname.lower() not in valid_table_names and tname.lower() not in cte_names:
            errors.append(f"Referenced table '{tname}' does not exist in the schema.")

    # Column check is intentionally lenient: sqlglot can't always resolve which
    # table a bare column belongs to without a full binder, so we only flag a
    # column name that doesn't exist ANYWHERE in the schema (or as a query alias).
    for col_exp in parsed.find_all(exp.Column):
        col_name = col_exp.name
        if not col_name or col_name == "*":
            continue
        if col_name.lower() not in all_col_names and col_name.lower() not in alias_names:
            errors.append(f"Referenced column '{col_name}' does not exist in the schema.")

    if errors:
        return ValidationResult(is_valid=False, sql=sql, errors=errors, warnings=warnings)

    # --- Enforce row limit (FR-5) ---
    final_sql = parsed.sql(dialect=dialect)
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
        "SELECT ';' AS example;",
        "SELECT 'delete drop insert' AS note FROM Artist;",
        "SELECT Name FROM Artist LIMIT 10",
        "DROP TABLE Artist",
        "SELECT * FROM Artist; DROP TABLE Artist;",
        "SELECT NotAColumn FROM Artist",
        "SELECT * FROM NotATable",
        "UPDATE Artist SET Name='x'",
    ]
    for q in tests:
        res = validate_sql(q, s)
        print(f"{q!r}\n  -> valid={res.is_valid}, sql={res.sql!r}, errors={res.errors}, warnings={res.warnings}")
