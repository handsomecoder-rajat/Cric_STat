"""Shared pytest fixtures for Phase 2 tool tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.db import create_schema, get_connection


@pytest.fixture()
def sample_db(tmp_path: Path) -> Path:
    """Create a small, deterministic SQLite cricket database for unit tests."""
    db_path = tmp_path / "test_cricket.db"
    conn = get_connection(db_path)
    try:
        create_schema(conn)
        with conn:
            conn.executemany(
                "INSERT INTO players (player_id, name, unique_name, cricinfo_id, batting_hand, bowler_type) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                [
                    ("ba607b88", "V Kohli", "V Kohli", "253802", None, None),
                    ("40caa465", "T Kohli", "T Kohli", "30288", None, None),
                    ("4a8a2e3b", "MS Dhoni", "MS Dhoni", "28081", None, None),
                    ("462411b3", "JJ Bumrah", "JJ Bumrah", "625383", None, None),
                    ("e62dd25d", "K Rabada", "K Rabada", "550215", None, None),
                    ("740742ef", "RG Sharma", "RG Sharma", "34102", None, None),
                    ("5d9a1a73", "R Sharma", "R Sharma", "364343", None, None),
                ],
            )
            conn.execute(
                "INSERT INTO matches (match_id, season, match_date, year, city, venue, team1, team2, winner) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    "100001",
                    "2023",
                    "2023-04-10",
                    2023,
                    "Bengaluru",
                    "M Chinnaswamy Stadium",
                    "Royal Challengers Bangalore",
                    "Mumbai Indians",
                    "Royal Challengers Bangalore",
                ),
            )
            conn.executemany(
                """
                INSERT INTO deliveries (
                    match_id, innings_number, is_super_over, batting_team, bowling_team,
                    over_number, phase, ball_in_over,
                    batter, batter_id, bowler, bowler_id, non_striker, non_striker_id,
                    runs_batter, runs_extras, runs_total,
                    extras_wides, extras_noballs, extras_byes, extras_legbyes, extras_penalty,
                    is_legal_delivery, is_wicket, wicket_kind, player_dismissed, player_dismissed_id, fielder
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        "100001", 1, 0, "Royal Challengers Bangalore", "Mumbai Indians",
                        0, "powerplay", 1,
                        "V Kohli", "ba607b88", "JJ Bumrah", "462411b3", "MS Dhoni", "4a8a2e3b",
                        4, 0, 4, 0, 0, 0, 0, 0, 1, 0, None, None, None, None,
                    ),
                    (
                        "100001", 1, 0, "Royal Challengers Bangalore", "Mumbai Indians",
                        0, "powerplay", 2,
                        "V Kohli", "ba607b88", "JJ Bumrah", "462411b3", "MS Dhoni", "4a8a2e3b",
                        0, 1, 1, 1, 0, 0, 0, 0, 0, 0, None, None, None, None,
                    ),
                    (
                        "100001", 1, 0, "Royal Challengers Bangalore", "Mumbai Indians",
                        19, "death", 1,
                        "MS Dhoni", "4a8a2e3b", "K Rabada", "e62dd25d", "V Kohli", "ba607b88",
                        6, 0, 6, 0, 0, 0, 0, 0, 1, 0, None, None, None, None,
                    ),
                    (
                        "100001", 1, 0, "Royal Challengers Bangalore", "Mumbai Indians",
                        19, "death", 2,
                        "MS Dhoni", "4a8a2e3b", "K Rabada", "e62dd25d", "V Kohli", "ba607b88",
                        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, "bowled", "MS Dhoni", "4a8a2e3b", None,
                    ),
                ],
            )
    finally:
        conn.close()
    return db_path
