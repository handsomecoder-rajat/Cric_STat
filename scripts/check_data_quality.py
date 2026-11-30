"""Data-quality checks for the Cricket Stats SQLite database.

Runs row-count summaries, required-field null checks, duplicate match checks,
and referential integrity checks. Exits with non-zero status if critical checks fail.

Usage:
    python scripts/check_data_quality.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_settings  # noqa: E402
from src.db import get_connection  # noqa: E402


def run_checks() -> int:
    """Execute data-quality checks and return exit code (0 = pass, 1 = fail)."""
    settings = get_settings()
    db_path = settings.database_path
    if not db_path.exists():
        print(
            f"[ERROR] Database not found at {db_path}. "
            "Run `python scripts/download_and_load.py` first."
        )
        return 1

    conn = get_connection(db_path, read_only=True)
    failures = 0

    try:
        print(f"=== Data Quality Report: {db_path.relative_to(PROJECT_ROOT)} ===\n")

        # 1. Row counts & season coverage
        print("1. Row Counts & Date Coverage")
        for table in ("matches", "deliveries", "players"):
            count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            print(f"   - {table:12s}: {count:,}")
            if count == 0:
                print(f"     [FAIL] Table `{table}` is empty!")
                failures += 1

        span = conn.execute(
            "SELECT MIN(match_date), MAX(match_date), COUNT(DISTINCT season) FROM matches"
        ).fetchone()
        print(f"   - Date range  : {span[0]} to {span[1]} ({span[2]} seasons)\n")

        # 2. Null checks on required vs expected-nullable columns
        print("2. Null Checks")
        required_checks: list[tuple[str, str]] = [
            ("matches", "season"),
            ("matches", "match_date"),
            ("matches", "venue"),
            ("matches", "team1"),
            ("matches", "team2"),
            ("deliveries", "match_id"),
            ("deliveries", "batter"),
            ("deliveries", "batter_id"),
            ("deliveries", "bowler"),
            ("deliveries", "bowler_id"),
            ("players", "name"),
        ]
        for table, col in required_checks:
            nulls = conn.execute(
                f"SELECT COUNT(*) FROM {table} WHERE {col} IS NULL OR {col} = ''"
            ).fetchone()[0]
            status = "PASS" if nulls == 0 else "FAIL"
            print(f"   - [{status}] {table}.{col}: {nulls} null/empty")
            if nulls > 0:
                failures += 1

        # Informational checks for legitimately nullable columns
        info_checks: list[tuple[str, str]] = [
            ("matches", "city"),
            ("matches", "winner"),
            ("players", "cricinfo_id"),
            ("players", "batting_hand"),
            ("players", "bowler_type"),
        ]
        for table, col in info_checks:
            nulls = conn.execute(
                f"SELECT COUNT(*) FROM {table} WHERE {col} IS NULL"
            ).fetchone()[0]
            print(f"   - [INFO] {table}.{col}: {nulls:,} NULL")
        print()

        # 3. Duplicate match checks
        print("3. Duplicate Match Checks")
        dup_ids = conn.execute(
            """
            SELECT match_id, COUNT(*) AS cnt
            FROM matches
            GROUP BY match_id
            HAVING cnt > 1
            """
        ).fetchall()
        print(
            f"   - [{'PASS' if not dup_ids else 'FAIL'}] "
            f"Duplicate match_id count: {len(dup_ids)}"
        )
        if dup_ids:
            failures += 1

        # Check potential duplicate fixtures (same date + sorted team pair + venue)
        dup_fixtures = conn.execute(
            """
            SELECT match_date,
                   CASE WHEN team1 < team2 THEN team1 ELSE team2 END AS t_a,
                   CASE WHEN team1 < team2 THEN team2 ELSE team1 END AS t_b,
                   COUNT(*) AS cnt
            FROM matches
            GROUP BY match_date, t_a, t_b
            HAVING cnt > 1
            """
        ).fetchall()
        print(
            f"   - [{'PASS' if not dup_fixtures else 'FAIL'}] "
            f"Same-date same-teams duplicate fixtures: {len(dup_fixtures)}"
        )
        if dup_fixtures:
            for row in dup_fixtures[:5]:
                print(f"       * {row['match_date']}: {row['t_a']} vs {row['t_b']} ({row['cnt']}x)")
            failures += 1
        print()

        # 4. Integrity & unregistered player check
        print("4. Referential & Registry Integrity")
        orphan_deliveries = conn.execute(
            """
            SELECT COUNT(*) FROM deliveries d
            LEFT JOIN matches m ON d.match_id = m.match_id
            WHERE m.match_id IS NULL
            """
        ).fetchone()[0]
        print(
            f"   - [{'PASS' if orphan_deliveries == 0 else 'FAIL'}] "
            f"Orphan deliveries without match: {orphan_deliveries}"
        )
        if orphan_deliveries > 0:
            failures += 1

        unreg_players = conn.execute(
            "SELECT COUNT(*) FROM players WHERE player_id LIKE 'unreg:%'"
        ).fetchone()[0]
        print(
            f"   - [INFO] Players missing Cricsheet registry ID: {unreg_players}"
        )

        # Quick sanity check on a well-known IPL batter
        kohli = conn.execute(
            """
            SELECT batter, COUNT(DISTINCT match_id) AS matches, SUM(runs_batter) AS runs
            FROM deliveries
            WHERE batter = 'V Kohli' AND is_super_over = 0
            GROUP BY batter
            """
        ).fetchall()
        if kohli:
            r = kohli[0]
            print(f"   - [SANITY] {r['batter']}: {r['matches']} innings, {r['runs']:,} IPL runs")

        print(f"\n=== Result: {'ALL CHECKS PASSED' if failures == 0 else f'{failures} CHECK(S) FAILED'} ===")
        return 0 if failures == 0 else 1
    finally:
        conn.close()


if __name__ == "__main__":
    sys.exit(run_checks())
