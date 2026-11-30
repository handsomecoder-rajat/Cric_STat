"""Schema and example-row inspector for LLM SQL generation prompts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.config import get_settings
from src.db import get_connection

TABLE_DESCRIPTIONS: dict[str, str] = {
    "players": "Unique IPL players resolved via the Cricsheet People Register.",
    "matches": "One row per IPL match with season, date, venue, teams, toss, and outcome.",
    "deliveries": "Ball-by-ball IPL records (1 row per delivery, including wides/no-balls and Super Overs).",
}

COLUMN_DESCRIPTIONS: dict[str, dict[str, str]] = {
    "players": {
        "player_id": "Primary key: Cricsheet 8-char persistent player identifier.",
        "name": "Player name used in match deliveries (e.g. 'V Kohli', 'MS Dhoni').",
        "unique_name": "Disambiguated Cricsheet name (used if two players share `name`).",
        "cricinfo_id": "ESPNcricinfo person ID.",
        "batting_hand": "Nullable ('LHB'/'RHB'); NULL unless enriched via optional player_styles.csv.",
        "bowler_type": "Nullable bowling style; NULL unless enriched via optional player_styles.csv.",
    },
    "matches": {
        "match_id": "Primary key: Cricsheet match ID.",
        "season": "IPL season label (e.g. '2007/08', '2020/21', '2024').",
        "match_date": "Match start date in YYYY-MM-DD format.",
        "year": "4-digit calendar year extracted from `match_date` (use for 'since 2020').",
        "city": "Host city (nullable for a few neutral/UAE matches).",
        "venue": "Stadium name.",
        "team1": "First listed team.",
        "team2": "Second listed team.",
        "toss_winner": "Team that won the toss.",
        "toss_decision": "'bat' or 'field'.",
        "winner": "Winning team (NULL for no result or tied matches decided by Super Over).",
        "eliminator": "Super Over winner when `outcome_result = 'tie'`.",
        "outcome_result": "Special outcome ('tie', 'no result') or NULL for normal win.",
        "win_by_runs": "Winning margin in runs (NULL if won by wickets/no result).",
        "win_by_wickets": "Winning margin in wickets (NULL if won by runs/no result).",
        "player_of_match": "Player of the Match awardee(s).",
        "stage": "Playoff stage (e.g. 'Final', 'Qualifier 1', 'Eliminator') or NULL.",
        "match_number": "Match number within the season (nullable).",
        "overs_per_side": "Scheduled overs per innings (typically 20).",
    },
    "deliveries": {
        "id": "Auto-increment surrogate primary key.",
        "match_id": "Foreign key -> matches.match_id.",
        "innings_number": "1-based innings number (1, 2; 3+ for Super Overs).",
        "is_super_over": "1 if Super Over delivery, 0 for regular innings (filter = 0 for standard stats).",
        "batting_team": "Team batting in this innings.",
        "bowling_team": "Team bowling in this innings.",
        "over_number": "0-indexed over (0 = 1st over, 19 = 20th over).",
        "phase": "'powerplay' (overs 0-5), 'middle' (6-14), 'death' (15+), or 'super_over'.",
        "ball_in_over": "1-based delivery sequence within the over.",
        "batter": "Striker name (matches players.name).",
        "batter_id": "Foreign key -> players.player_id.",
        "bowler": "Bowler name (matches players.name).",
        "bowler_id": "Foreign key -> players.player_id.",
        "non_striker": "Non-striker name.",
        "non_striker_id": "Foreign key -> players.player_id.",
        "runs_batter": "Runs scored off the bat.",
        "runs_extras": "Extra runs on this delivery.",
        "runs_total": "Total runs scored on this delivery (`runs_batter + runs_extras`).",
        "extras_wides": "Wide runs (0 if not a wide).",
        "extras_noballs": "No-ball runs (0 if not a no-ball).",
        "extras_byes": "Bye runs.",
        "extras_legbyes": "Leg-bye runs.",
        "extras_penalty": "Penalty runs.",
        "is_legal_delivery": "1 if legal ball (`extras_wides = 0 AND extras_noballs = 0`), else 0.",
        "is_wicket": "1 if a dismissal occurred on this delivery, else 0.",
        "wicket_kind": "Dismissal type ('caught', 'bowled', 'lbw', 'run out', 'stumped', etc.).",
        "player_dismissed": "Dismissed batter name (NULL if no wicket).",
        "player_dismissed_id": "Foreign key -> players.player_id.",
        "fielder": "Involved fielder name(s) (NULL if none).",
    },
}

CRICKET_SQL_NOTES = """Cricket SQL Rules (SQLite):
- Exclude Super Overs for standard career/season stats using `is_super_over = 0`.
- Batter balls faced = `SUM(CASE WHEN extras_wides = 0 THEN 1 ELSE 0 END)` (no-balls count as balls faced; wides do not).
- Batter strike rate = `ROUND(SUM(runs_batter) * 100.0 / NULLIF(SUM(CASE WHEN extras_wides = 0 THEN 1 ELSE 0 END), 0), 2)`.
- Bowler runs conceded = `SUM(runs_batter + extras_wides + extras_noballs)` (byes/leg-byes do not count against the bowler).
- Bowler economy = `ROUND(SUM(runs_batter + extras_wides + extras_noballs) * 6.0 / NULLIF(SUM(is_legal_delivery), 0), 2)`.
- Bowler wickets = `SUM(CASE WHEN is_wicket = 1 AND wicket_kind NOT IN ('run out', 'retired hurt', 'retired out', 'obstructing the field') THEN 1 ELSE 0 END)`.
- Note on player styles: `players.batting_hand` and `players.bowler_type` are NULL unless enriched; never assume values when NULL.
"""


def _format_value(val: Any) -> str:
    """Format a cell value compactly for prompt display."""
    if val is None:
        return "NULL"
    text = str(val)
    return text if len(text) <= 40 else text[:37] + "..."


def get_schema(db_path: Path | None = None, sample_rows: int = 3) -> str:
    """Return table/column descriptions, SQL cricket rules, and sample rows for the LLM prompt."""
    resolved_db = db_path or get_settings().database_path
    if not resolved_db.exists():
        raise FileNotFoundError(f"Database not found at {resolved_db}")

    sample_limit = max(0, min(sample_rows, 10))
    conn = get_connection(resolved_db, read_only=True)

    try:
        tables = [
            r["name"]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
        ]
        # Display in logical order: matches, deliveries, players, plus any others
        preferred = ["matches", "deliveries", "players"]
        ordered_tables = [t for t in preferred if t in tables] + [
            t for t in tables if t not in preferred
        ]

        sections: list[str] = ["### SQLite Database Schema\n"]
        for table in ordered_tables:
            desc = TABLE_DESCRIPTIONS.get(table, "Database table.")
            row_count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            sections.append(f"#### Table `{table}` ({row_count:,} rows)\n{desc}\n")

            cols_info = conn.execute(f"PRAGMA table_info({table})").fetchall()
            col_docs = COLUMN_DESCRIPTIONS.get(table, {})
            sections.append("Columns:")
            for col in cols_info:
                cname = col["name"]
                ctype = col["type"] or "ANY"
                cdesc = col_docs.get(cname, "")
                suffix = f" — {cdesc}" if cdesc else ""
                sections.append(f"- `{cname}` ({ctype}){suffix}")

            if sample_limit > 0:
                samples = conn.execute(
                    f"SELECT * FROM {table} LIMIT ?", (sample_limit,)
                ).fetchall()
                if samples:
                    col_names = list(samples[0].keys())
                    sections.append(f"\nExample rows (`LIMIT {sample_limit}`):")
                    sections.append("| " + " | ".join(col_names) + " |")
                    sections.append("| " + " | ".join("---" for _ in col_names) + " |")
                    for row in samples:
                        vals = [_format_value(row[c]) for c in col_names]
                        sections.append("| " + " | ".join(vals) + " |")

            sections.append("")

        sections.append(CRICKET_SQL_NOTES.strip())
        return "\n".join(sections)
    finally:
        conn.close()
