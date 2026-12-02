"""
FR-6: Execution.

Executes already-validated SQL against a read-only SQLite connection with a
cross-platform wall-clock timeout (via SQLite's `set_progress_handler`), and
captures results or error messages for the self-correction loop.

NFR Safety note: validator.py already enforces SELECT-only, but this module
also opens the connection in SQLite's own read-only mode (uri=true,
mode=ro) so that even a validator bug or a bypass can't write to the DB.
This is the "read-only at the database level, not just prompt-level"
requirement from section 8 of the PRD.
"""
from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path


class QueryTimeoutError(Exception):
    pass


@dataclass
class ExecutionResult:
    success: bool
    columns: list[str] = field(default_factory=list)
    rows: list[tuple] = field(default_factory=list)
    error: str | None = None
    elapsed_seconds: float = 0.0


def _read_only_connection(db_path: str) -> sqlite3.Connection:
    # uri=True + mode=ro: SQLite itself refuses any write, independent of
    # what SQL text got through. Path.resolve().as_uri() works reliably on
    # both Windows and POSIX, including temp paths with spaces/backslashes.
    resolved = Path(db_path).resolve()
    if not resolved.exists():
        raise sqlite3.OperationalError(f"Database file not found: {db_path}")
    uri = f"{resolved.as_uri()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    # Spider includes a few TEXT values with invalid UTF-8 bytes. Preserve
    # valid text and replace only undecodable sequences so those rows remain
    # comparable between generated and gold query results.
    conn.text_factory = lambda value: value.decode("utf-8", errors="replace")
    return conn


def execute_sql(sql: str, db_path: str, timeout_seconds: float = 10) -> ExecutionResult:
    start = time.monotonic()
    deadline = start + timeout_seconds
    timed_out = False
    conn: sqlite3.Connection | None = None
    cur: sqlite3.Cursor | None = None

    def _progress_handler() -> int:
        nonlocal timed_out
        if time.monotonic() >= deadline:
            timed_out = True
            return 1  # Non-zero aborts the running SQLite VM query
        return 0

    try:
        conn = _read_only_connection(db_path)
        # Check every 1000 SQLite virtual-machine steps (~sub-millisecond overhead).
        conn.set_progress_handler(_progress_handler, 1000)
        cur = conn.cursor()
        cur.execute(sql)
        columns = [d[0] for d in cur.description] if cur.description else []
        rows = cur.fetchall()
        elapsed = time.monotonic() - start
        return ExecutionResult(
            success=True, columns=columns, rows=rows, elapsed_seconds=elapsed
        )
    except sqlite3.Error as e:
        elapsed = time.monotonic() - start
        if timed_out:
            return ExecutionResult(
                success=False,
                error=f"Query exceeded {timeout_seconds}s timeout",
                elapsed_seconds=elapsed,
            )
        return ExecutionResult(
            success=False, error=str(e), elapsed_seconds=elapsed
        )
    except Exception as e:
        return ExecutionResult(
            success=False,
            error=f"Unexpected error: {e}",
            elapsed_seconds=time.monotonic() - start,
        )
    finally:
        if cur is not None:
            try:
                cur.close()
            except sqlite3.Error:
                pass
        if conn is not None:
            try:
                conn.set_progress_handler(None, 0)
            except sqlite3.Error:
                pass
            try:
                conn.close()
            except sqlite3.Error:
                pass


if __name__ == "__main__":
    print("-- valid SELECT --")
    print(execute_sql("SELECT Name FROM Artist LIMIT 3", "data/chinook.sqlite"))

    print("\n-- write attempt against read-only connection --")
    print(execute_sql("DELETE FROM Artist WHERE ArtistId = 1", "data/chinook.sqlite"))

    print("\n-- bad column --")
    print(execute_sql("SELECT NotAColumn FROM Artist LIMIT 3", "data/chinook.sqlite"))

    print("\n-- timeout test (recursive CTE) --")
    heavy = "WITH RECURSIVE cnt(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM cnt WHERE x < 100000000) SELECT COUNT(*) FROM cnt"
    print(execute_sql(heavy, "data/chinook.sqlite", timeout_seconds=0.1))
