"""Safe, read-only SQLite query execution tool."""

from __future__ import annotations

import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.config import get_settings
from src.db import get_connection

# Statements/keywords that must never appear outside string literals or comments.
FORBIDDEN_KEYWORDS: tuple[str, ...] = (
    "INSERT",
    "UPDATE",
    "DELETE",
    "DROP",
    "ALTER",
    "CREATE",
    "REPLACE",
    "TRUNCATE",
    "ATTACH",
    "DETACH",
    "PRAGMA",
    "VACUUM",
    "REINDEX",
    "BEGIN",
    "COMMIT",
    "ROLLBACK",
    "SAVEPOINT",
    "RELEASE",
    "ANALYZE",
    "EXPLAIN",
)

_FORBIDDEN_RE = re.compile(
    r"\b(" + "|".join(FORBIDDEN_KEYWORDS) + r")\b",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class SQLResult:
    """Structured result returned by `run_sql`."""

    ok: bool
    sql: str
    columns: list[str]
    rows: list[dict[str, Any]]
    row_count: int
    truncated: bool
    elapsed_ms: float
    error: str | None = None


def _strip_comments_and_literals(sql: str) -> str:
    """Remove SQL comments and single/double-quoted literals for safe keyword checks."""
    out: list[str] = []
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        # Line comment: -- ... \n
        if ch == "-" and i + 1 < n and sql[i + 1] == "-":
            while i < n and sql[i] != "\n":
                i += 1
            out.append(" ")
            continue
        # Block comment: /* ... */
        if ch == "/" and i + 1 < n and sql[i + 1] == "*":
            i += 2
            while i + 1 < n and not (sql[i] == "*" and sql[i + 1] == "/"):
                i += 1
            i += 2
            out.append(" ")
            continue
        # Quoted string or identifier literal ('...' or "...")
        if ch in ("'", '"'):
            quote = ch
            i += 1
            while i < n:
                if sql[i] == quote:
                    # Escaped doubled quote '' or ""
                    if i + 1 < n and sql[i + 1] == quote:
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            out.append(" '' ")
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def validate_select_sql(sql: str) -> str:
    """Validate that `sql` is a single read-only SELECT (or WITH ... SELECT) statement.

    Returns the cleaned SQL string (trailing semicolon stripped) or raises ValueError.
    """
    cleaned = sql.strip()
    if not cleaned:
        raise ValueError("SQL query is empty.")

    # Strip a single trailing semicolon (common in LLM-generated SQL)
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].rstrip()

    stripped = _strip_comments_and_literals(cleaned).strip()
    if not stripped:
        raise ValueError("SQL query contains only comments.")

    # Block stacked/multiple statements
    if ";" in stripped:
        raise ValueError("Multiple SQL statements are not allowed.")

    # Must begin with SELECT or WITH (CTE)
    first_word_match = re.match(r"^\s*([A-Za-z_]+)", stripped)
    if not first_word_match:
        raise ValueError("Could not identify SQL statement type.")
    first_word = first_word_match.group(1).upper()
    if first_word not in ("SELECT", "WITH"):
        raise ValueError(
            f"Only SELECT (or WITH ... SELECT) queries are allowed; got '{first_word}'."
        )

    # Reject destructive or admin keywords anywhere in the statement
    forbidden_match = _FORBIDDEN_RE.search(stripped)
    if forbidden_match:
        kw = forbidden_match.group(1).upper()
        raise ValueError(f"Forbidden SQL keyword detected: '{kw}'.")

    return cleaned


def run_sql(
    sql: str,
    db_path: Path | None = None,
    max_rows: int = 100,
    timeout_seconds: float = 5.0,
) -> SQLResult:
    """Execute a read-only SELECT query against the SQLite database.

    Enforces:
    - SELECT/WITH-only validation & destructive keyword blocking
    - SQLite URI `mode=ro` + `PRAGMA query_only = ON`
    - Row limit (`max_rows`, clamped between 1 and 500)
    - Execution timeout via `sqlite3.Connection.set_progress_handler`
    """
    start = time.monotonic()
    resolved_db = db_path or get_settings().database_path
    clamped_limit = max(1, min(max_rows, 500))

    try:
        cleaned_sql = validate_select_sql(sql)
    except ValueError as exc:
        return SQLResult(
            ok=False,
            sql=sql.strip(),
            columns=[],
            rows=[],
            row_count=0,
            truncated=False,
            elapsed_ms=round((time.monotonic() - start) * 1000, 2),
            error=str(exc),
        )

    if not resolved_db.exists():
        return SQLResult(
            ok=False,
            sql=cleaned_sql,
            columns=[],
            rows=[],
            row_count=0,
            truncated=False,
            elapsed_ms=round((time.monotonic() - start) * 1000, 2),
            error=f"Database not found at {resolved_db}",
        )

    conn: sqlite3.Connection | None = None
    try:
        conn = get_connection(resolved_db, read_only=True)
        conn.execute("PRAGMA query_only = ON;")

        # Abort runaway queries by checking elapsed wall time every 10,000 VM steps
        deadline = start + timeout_seconds

        def _check_timeout() -> int:
            return 1 if time.monotonic() > deadline else 0

        conn.set_progress_handler(_check_timeout, 10_000)

        cursor = conn.execute(cleaned_sql)
        columns = [desc[0] for desc in (cursor.description or [])]
        fetched = cursor.fetchmany(clamped_limit + 1)
        truncated = len(fetched) > clamped_limit
        limited_rows = fetched[:clamped_limit]
        row_dicts = [dict(zip(columns, row)) for row in limited_rows]

        return SQLResult(
            ok=True,
            sql=cleaned_sql,
            columns=columns,
            rows=row_dicts,
            row_count=len(row_dicts),
            truncated=truncated,
            elapsed_ms=round((time.monotonic() - start) * 1000, 2),
            error=None,
        )
    except sqlite3.OperationalError as exc:
        msg = str(exc)
        if "interrupted" in msg.lower():
            msg = f"Query timed out after {timeout_seconds:.1f}s."
        return SQLResult(
            ok=False,
            sql=cleaned_sql,
            columns=[],
            rows=[],
            row_count=0,
            truncated=False,
            elapsed_ms=round((time.monotonic() - start) * 1000, 2),
            error=msg,
        )
    except sqlite3.Error as exc:
        return SQLResult(
            ok=False,
            sql=cleaned_sql,
            columns=[],
            rows=[],
            row_count=0,
            truncated=False,
            elapsed_ms=round((time.monotonic() - start) * 1000, 2),
            error=str(exc),
        )
    finally:
        if conn is not None:
            conn.set_progress_handler(None, 0)
            conn.close()
