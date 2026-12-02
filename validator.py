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
from sqlglot.errors import OptimizeError
from sqlglot.optimizer.qualify import qualify
from sqlglot.optimizer.scope import traverse_scope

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

    # --- Table/column existence and scope-aware binding ---
    valid_table_names = {t.lower() for t in schema.table_names()}
    table_name_map = {t.lower(): t for t in schema.table_names()}
    cte_names = {cte.alias_or_name.lower() for cte in parsed.find_all(exp.CTE) if cte.alias_or_name}
    for table_exp in parsed.find_all(exp.Table):
        tname = table_exp.name
        if not tname:
            continue
        if tname.lower() not in valid_table_names and tname.lower() not in cte_names:
            errors.append(f"Referenced table '{tname}' does not exist in the schema.")

    # SQLGlot's scope-aware qualifier resolves aliases, CTE output columns,
    # qualified references, and ambiguous bare columns against this schema.
    schema_mapping = {
        table.name: {column.name: column.type for column in table.columns}
        for table in schema.tables.values()
    }
    for scope in traverse_scope(parsed):
        source_tables = [
            source.name.lower()
            for source in scope.sources.values()
            if isinstance(source, exp.Table) and source.name.lower() in valid_table_names
        ]
        for column in scope.columns:
            if column.table or not column.name or column.name == "*":
                continue
            matching_tables = [
                table_name
                for table_name in source_tables
                if column.name.lower() in {
                    c.name.lower() for c in schema.tables[table_name_map[table_name]].columns
                }
            ]
            if len(matching_tables) > 1:
                errors.append(
                    f"Ambiguous column '{column.name}' is present in multiple source tables: "
                    f"{', '.join(matching_tables)}. Qualify it with a table or alias."
                )
                break
    try:
        qualify(
            parsed.copy(),
            dialect=dialect,
            schema=schema_mapping,
            validate_qualify_columns=True,
        )
    except OptimizeError as exc:
        original_name = next(
            (column.name for column in parsed.find_all(exp.Column)
             if column.name.lower() in str(exc).lower()),
            None,
        )
        prefix = f"Referenced column '{original_name}' could not be resolved" if original_name else "Column reference could not be resolved"
        errors.append(f"{prefix}: {exc}")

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
