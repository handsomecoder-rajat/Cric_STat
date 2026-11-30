"""SQLite schema definition and connection helper for IPL ball-by-ball data."""

from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS players (
    player_id       TEXT PRIMARY KEY,
    name            TEXT NOT NULL,
    unique_name     TEXT,
    cricinfo_id     TEXT,
    batting_hand    TEXT,   -- Nullable: not provided by Cricsheet; optional enrichment
    bowler_type     TEXT    -- Nullable: not provided by Cricsheet; optional enrichment
);

CREATE TABLE IF NOT EXISTS matches (
    match_id            TEXT PRIMARY KEY,
    season              TEXT NOT NULL,
    match_date          TEXT NOT NULL,
    year                INTEGER NOT NULL,
    city                TEXT,
    venue               TEXT NOT NULL,
    team1               TEXT NOT NULL,
    team2               TEXT NOT NULL,
    toss_winner         TEXT,
    toss_decision       TEXT,
    winner              TEXT,
    eliminator          TEXT,
    outcome_result      TEXT,
    win_by_runs         INTEGER,
    win_by_wickets      INTEGER,
    player_of_match     TEXT,
    stage               TEXT,
    match_number        INTEGER,
    overs_per_side      INTEGER NOT NULL DEFAULT 20
);

CREATE TABLE IF NOT EXISTS deliveries (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    match_id            TEXT NOT NULL REFERENCES matches(match_id),
    innings_number      INTEGER NOT NULL,
    is_super_over       INTEGER NOT NULL DEFAULT 0,
    batting_team        TEXT NOT NULL,
    bowling_team        TEXT NOT NULL,
    over_number         INTEGER NOT NULL,  -- 0-indexed (0 = 1st over, 19 = 20th over)
    phase               TEXT NOT NULL,     -- 'powerplay' (0-5), 'middle' (6-14), 'death' (15+), 'super_over'
    ball_in_over        INTEGER NOT NULL,  -- 1-indexed sequence within the over
    batter              TEXT NOT NULL,
    batter_id           TEXT REFERENCES players(player_id),
    bowler              TEXT NOT NULL,
    bowler_id           TEXT REFERENCES players(player_id),
    non_striker         TEXT NOT NULL,
    non_striker_id      TEXT REFERENCES players(player_id),
    runs_batter         INTEGER NOT NULL,
    runs_extras         INTEGER NOT NULL,
    runs_total          INTEGER NOT NULL,
    extras_wides        INTEGER NOT NULL DEFAULT 0,
    extras_noballs      INTEGER NOT NULL DEFAULT 0,
    extras_byes         INTEGER NOT NULL DEFAULT 0,
    extras_legbyes      INTEGER NOT NULL DEFAULT 0,
    extras_penalty      INTEGER NOT NULL DEFAULT 0,
    is_legal_delivery   INTEGER NOT NULL,  -- 1 if not wide and not no-ball, else 0
    is_wicket           INTEGER NOT NULL DEFAULT 0,
    wicket_kind         TEXT,
    player_dismissed    TEXT,
    player_dismissed_id TEXT REFERENCES players(player_id),
    fielder             TEXT
);

-- Indexes for common player, phase, and match-level filters
CREATE INDEX IF NOT EXISTS idx_players_name ON players(name);
CREATE INDEX IF NOT EXISTS idx_players_unique_name ON players(unique_name);
CREATE INDEX IF NOT EXISTS idx_matches_year ON matches(year);
CREATE INDEX IF NOT EXISTS idx_matches_season ON matches(season);
CREATE INDEX IF NOT EXISTS idx_deliveries_match ON deliveries(match_id);
CREATE INDEX IF NOT EXISTS idx_deliveries_batter ON deliveries(batter);
CREATE INDEX IF NOT EXISTS idx_deliveries_batter_id ON deliveries(batter_id);
CREATE INDEX IF NOT EXISTS idx_deliveries_bowler ON deliveries(bowler);
CREATE INDEX IF NOT EXISTS idx_deliveries_bowler_id ON deliveries(bowler_id);
CREATE INDEX IF NOT EXISTS idx_deliveries_phase ON deliveries(phase);
"""


def get_connection(db_path: Path, read_only: bool = False) -> sqlite3.Connection:
    """Open a SQLite connection with foreign keys enabled and Row factory set."""
    if read_only:
        uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
    else:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(db_path)

    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def create_schema(conn: sqlite3.Connection) -> None:
    """Create all tables and indexes if they do not already exist."""
    conn.executescript(SCHEMA_SQL)
    conn.commit()
