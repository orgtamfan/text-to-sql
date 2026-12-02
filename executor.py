"""
FR-6: Execution.

Executes already-validated SQL against a read-only SQLite connection with a
timeout, and captures results or error messages for the self-correction loop.

NFR Safety note: validator.py already enforces SELECT-only, but this module
also opens the connection in SQLite's own read-only mode (uri=true,
mode=ro) so that even a validator bug or a bypass can't write to the DB.
This is the "read-only at the database level, not just prompt-level"
requirement from section 8 of the PRD.
"""
from __future__ import annotations

import signal
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import dataclass, field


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
    # what SQL text got through. This is the actual safety boundary; the
    # validator is a fast-fail / better-error-message layer in front of it.
    uri = f"file:{db_path}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    return conn


@contextmanager
def _timeout(seconds: int):
    """Wall-clock timeout for the query using SIGALRM on Unix; no-op on Windows."""
    if not hasattr(signal, "SIGALRM"):
        yield
        return

    def _handler(signum, frame):
        raise QueryTimeoutError(f"Query exceeded {seconds}s timeout")

    old_handler = signal.signal(signal.SIGALRM, _handler)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)


def execute_sql(sql: str, db_path: str, timeout_seconds: int = 10) -> ExecutionResult:
    start = time.monotonic()
    try:
        with _timeout(timeout_seconds):
            conn = _read_only_connection(db_path)
            try:
                cur = conn.cursor()
                cur.execute(sql)
                columns = [d[0] for d in cur.description] if cur.description else []
                rows = cur.fetchall()
                elapsed = time.monotonic() - start
                return ExecutionResult(
                    success=True, columns=columns, rows=rows, elapsed_seconds=elapsed
                )
            finally:
                conn.close()
    except QueryTimeoutError as e:
        return ExecutionResult(success=False, error=str(e), elapsed_seconds=time.monotonic() - start)
    except sqlite3.Error as e:
        # sqlite3.OperationalError covers both real syntax errors that slipped
        # past sqlglot AND "attempt to write a readonly database" if validation
        # were ever bypassed -- both are useful signals to feed back to the LLM.
        return ExecutionResult(success=False, error=str(e), elapsed_seconds=time.monotonic() - start)
    except Exception as e:
        return ExecutionResult(success=False, error=f"Unexpected error: {e}", elapsed_seconds=time.monotonic() - start)


if __name__ == "__main__":
    print("-- valid SELECT --")
    r = execute_sql("SELECT Name FROM Artist LIMIT 3", "data/chinook.sqlite")
    print(r)

    print("\n-- write attempt against read-only connection (should fail even though it's a single statement) --")
    r = execute_sql("DELETE FROM Artist WHERE ArtistId = 1", "data/chinook.sqlite")
    print(r)

    print("\n-- bad column (should surface sqlite's own error message) --")
    r = execute_sql("SELECT NotAColumn FROM Artist LIMIT 3", "data/chinook.sqlite")
    print(r)
