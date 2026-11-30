"""Tests for `src.tools.sql_runner`."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.tools.sql_runner import run_sql


def test_select_query_succeeds(sample_db: Path) -> None:
    res = run_sql(
        "SELECT batter, SUM(runs_batter) AS runs FROM deliveries GROUP BY batter ORDER BY runs DESC;",
        db_path=sample_db,
    )
    assert res.ok is True
    assert res.error is None
    assert res.columns == ["batter", "runs"]
    assert res.row_count == 2
    assert res.rows[0] == {"batter": "MS Dhoni", "runs": 6}
    assert res.rows[1] == {"batter": "V Kohli", "runs": 4}
    assert res.truncated is False


def test_cte_with_query_allowed(sample_db: Path) -> None:
    res = run_sql(
        """
        WITH totals AS (
            SELECT batter, SUM(runs_batter) AS runs FROM deliveries GROUP BY batter
        )
        SELECT batter, runs FROM totals WHERE runs > 4
        """,
        db_path=sample_db,
    )
    assert res.ok is True
    assert res.rows == [{"batter": "MS Dhoni", "runs": 6}]


def test_string_literal_containing_keyword_is_allowed(sample_db: Path) -> None:
    res = run_sql(
        "SELECT name FROM players WHERE name != 'DROP TABLE players'",
        db_path=sample_db,
    )
    assert res.ok is True
    assert res.row_count == 7


@pytest.mark.parametrize(
    "bad_sql",
    [
        "",
        "   -- just a comment",
        "DROP TABLE players",
        "DELETE FROM deliveries",
        "INSERT INTO players (player_id, name) VALUES ('x', 'y')",
        "UPDATE players SET name = 'hacked'",
        "ALTER TABLE players ADD COLUMN extra TEXT",
        "CREATE TABLE evil (id INT)",
        "PRAGMA table_info(players)",
        "ATTACH DATABASE 'evil.db' AS evil",
        "SELECT 1; DROP TABLE players",
        "/* trick */ DELETE FROM matches",
        "WITH x AS (SELECT 1) DELETE FROM players",
    ],
)
def test_destructive_and_non_select_queries_blocked(
    sample_db: Path, bad_sql: str
) -> None:
    res = run_sql(bad_sql, db_path=sample_db)
    assert res.ok is False
    assert res.error is not None
    assert res.rows == []


def test_row_limit_truncates_results(sample_db: Path) -> None:
    res = run_sql("SELECT player_id, name FROM players ORDER BY name", db_path=sample_db, max_rows=3)
    assert res.ok is True
    assert res.row_count == 3
    assert res.truncated is True


def test_timeout_aborts_long_running_query(sample_db: Path) -> None:
    slow_sql = """
    WITH RECURSIVE cnt(x) AS (
        SELECT 1
        UNION ALL
        SELECT x + 1 FROM cnt WHERE x < 5000000
    )
    SELECT COUNT(*) AS total FROM cnt
    """
    res = run_sql(slow_sql, db_path=sample_db, timeout_seconds=0.02)
    assert res.ok is False
    assert res.error is not None
    assert "timed out" in res.error.lower()


def test_syntax_error_returns_structured_error(sample_db: Path) -> None:
    res = run_sql("SELECT * FROMM deliveries", db_path=sample_db)
    assert res.ok is False
    assert res.error is not None
