"""Download Cricsheet IPL JSON data + people register and load them into SQLite.

Data source: https://cricsheet.org/ (Open Data Commons Attribution License 1.0)
Usage:
    python scripts/download_and_load.py
    python scripts/download_and_load.py --force-download
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

# Allow running directly as `python scripts/download_and_load.py` from repo root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_settings  # noqa: E402
from src.db import create_schema, get_connection  # noqa: E402


def download_file(url: str, dest: Path, force: bool = False) -> Path:
    """Download a file from `url` to `dest` if missing or `force=True`."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        print(f"[skip] Using cached {dest.relative_to(PROJECT_ROOT)}")
        return dest

    print(f"[download] {url} -> {dest.relative_to(PROJECT_ROOT)}")
    req = urllib.request.Request(url, headers={"User-Agent": "CricketStatsAgent/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, dest.open("wb") as out:
        while chunk := resp.read(1024 * 64):
            out.write(chunk)
    return dest


def load_people_register(people_csv_path: Path) -> dict[str, dict[str, str | None]]:
    """Parse Cricsheet's `people.csv` keyed by 8-char Cricsheet `identifier`."""
    register: dict[str, dict[str, str | None]] = {}
    with people_csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            pid = (row.get("identifier") or "").strip()
            if not pid:
                continue
            register[pid] = {
                "name": (row.get("name") or "").strip(),
                "unique_name": (row.get("unique_name") or "").strip() or None,
                "cricinfo_id": (row.get("key_cricinfo") or "").strip() or None,
            }
    return register


def load_optional_player_styles(
    styles_csv_path: Path,
) -> dict[str, tuple[str | None, str | None]]:
    """Load optional `data/player_styles.csv` if present.

    Expected header: player_id,batting_hand,bowler_type
    Returns empty dict when file does not exist (never fabricates styles).
    """
    if not styles_csv_path.exists():
        return {}

    styles: dict[str, tuple[str | None, str | None]] = {}
    with styles_csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            pid = (row.get("player_id") or "").strip()
            if not pid:
                continue
            hand = (row.get("batting_hand") or "").strip() or None
            bowler_type = (row.get("bowler_type") or "").strip() or None
            styles[pid] = (hand, bowler_type)
    print(f"[enrich] Loaded {len(styles)} player style rows from {styles_csv_path.name}")
    return styles


def classify_phase(over_number: int, is_super_over: bool) -> str:
    """Map a 0-indexed over number to T20 match phase."""
    if is_super_over:
        return "super_over"
    if over_number <= 5:
        return "powerplay"
    if over_number <= 14:
        return "middle"
    return "death"


def parse_match_json(
    match_id: str,
    data: dict[str, Any],
    people_register: dict[str, dict[str, str | None]],
    players_seen: dict[str, dict[str, str | None]],
) -> tuple[tuple[Any, ...], list[tuple[Any, ...]]]:
    """Extract one `matches` row and all `deliveries` rows from a Cricsheet JSON file."""
    info = data["info"]
    registry_people: dict[str, str] = info.get("registry", {}).get("people", {})

    def ensure_player(player_name: str | None) -> str | None:
        if not player_name:
            return None
        pid = registry_people.get(player_name)
        if not pid:
            # Deterministic fallback only if Cricsheet's match registry omitted a player
            pid = f"unreg:{player_name}"
        if pid not in players_seen:
            reg = people_register.get(pid, {})
            players_seen[pid] = {
                "player_id": pid,
                "name": player_name,
                "unique_name": reg.get("unique_name") or player_name,
                "cricinfo_id": reg.get("cricinfo_id"),
            }
        return pid

    # Ensure every squad member listed in `info.players` is registered too
    for team_players in info.get("players", {}).values():
        for pname in team_players:
            ensure_player(pname)

    dates = info.get("dates", [])
    match_date = str(dates[0])
    year = int(match_date[:4])
    teams = info.get("teams", [])
    team1 = teams[0] if len(teams) > 0 else ""
    team2 = teams[1] if len(teams) > 1 else ""

    toss = info.get("toss", {})
    outcome = info.get("outcome", {})
    outcome_by = outcome.get("by", {})
    event = info.get("event", {})
    pom_list = info.get("player_of_match", [])

    match_row = (
        match_id,
        str(info.get("season", year)),
        match_date,
        year,
        info.get("city"),
        info.get("venue", ""),
        team1,
        team2,
        toss.get("winner"),
        toss.get("decision"),
        outcome.get("winner"),
        outcome.get("eliminator"),
        outcome.get("result"),
        outcome_by.get("runs"),
        outcome_by.get("wickets"),
        ", ".join(pom_list) if pom_list else None,
        event.get("stage"),
        event.get("match_number"),
        int(info.get("overs", 20)),
    )

    delivery_rows: list[tuple[Any, ...]] = []
    for innings_idx, innings in enumerate(data.get("innings", []), start=1):
        batting_team = innings.get("team", "")
        bowling_team = team2 if batting_team == team1 else team1
        is_super_over = bool(innings.get("super_over", False))

        for over_obj in innings.get("overs", []):
            over_number = int(over_obj["over"])
            phase = classify_phase(over_number, is_super_over)

            for ball_idx, delivery in enumerate(over_obj.get("deliveries", []), start=1):
                batter = delivery["batter"]
                bowler = delivery["bowler"]
                non_striker = delivery["non_striker"]

                batter_id = ensure_player(batter)
                bowler_id = ensure_player(bowler)
                non_striker_id = ensure_player(non_striker)

                runs = delivery.get("runs", {})
                extras = delivery.get("extras", {})
                wides = int(extras.get("wides", 0))
                noballs = int(extras.get("noballs", 0))
                byes = int(extras.get("byes", 0))
                legbyes = int(extras.get("legbyes", 0))
                penalty = int(extras.get("penalty", 0))
                is_legal = 1 if (wides == 0 and noballs == 0) else 0

                wickets = delivery.get("wickets", [])
                is_wicket = 1 if wickets else 0
                wicket_kind: str | None = None
                player_dismissed: str | None = None
                player_dismissed_id: str | None = None
                fielder_str: str | None = None

                if wickets:
                    # Standard deliveries have 1 wicket; if 2 ever occur, record primary
                    w = wickets[0]
                    wicket_kind = w.get("kind")
                    player_dismissed = w.get("player_out")
                    player_dismissed_id = ensure_player(player_dismissed)
                    fielders = [
                        f["name"] for f in w.get("fielders", []) if f.get("name")
                    ]
                    fielder_str = ", ".join(fielders) if fielders else None

                delivery_rows.append(
                    (
                        match_id,
                        innings_idx,
                        1 if is_super_over else 0,
                        batting_team,
                        bowling_team,
                        over_number,
                        phase,
                        ball_idx,
                        batter,
                        batter_id,
                        bowler,
                        bowler_id,
                        non_striker,
                        non_striker_id,
                        int(runs.get("batter", 0)),
                        int(runs.get("extras", 0)),
                        int(runs.get("total", 0)),
                        wides,
                        noballs,
                        byes,
                        legbyes,
                        penalty,
                        is_legal,
                        is_wicket,
                        wicket_kind,
                        player_dismissed,
                        player_dismissed_id,
                        fielder_str,
                    )
                )

    return match_row, delivery_rows


def ingest(force_download: bool = False) -> None:
    """Download Cricsheet IPL JSON + people.csv and rebuild the SQLite database."""
    settings = get_settings()
    raw_dir = settings.raw_data_dir
    zip_path = download_file(
        settings.cricsheet_ipl_url, raw_dir / "ipl_json.zip", force=force_download
    )
    people_path = download_file(
        settings.cricsheet_people_url, raw_dir / "people.csv", force=force_download
    )

    print("[parse] Reading Cricsheet people register...")
    people_register = load_people_register(people_path)
    styles = load_optional_player_styles(PROJECT_ROOT / "data" / "player_styles.csv")

    match_rows: list[tuple[Any, ...]] = []
    delivery_rows: list[tuple[Any, ...]] = []
    players_seen: dict[str, dict[str, str | None]] = {}

    print("[parse] Parsing IPL match JSON files from archive...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        json_names = sorted(
            name for name in zf.namelist() if name.lower().endswith(".json")
        )
        for name in json_names:
            match_id = Path(name).stem
            with zf.open(name) as f:
                data = json.load(f)
            m_row, d_rows = parse_match_json(
                match_id, data, people_register, players_seen
            )
            match_rows.append(m_row)
            delivery_rows.extend(d_rows)

    player_rows = []
    for pid, p in players_seen.items():
        hand, btype = styles.get(pid, (None, None))
        player_rows.append(
            (pid, p["name"], p["unique_name"], p["cricinfo_id"], hand, btype)
        )

    # Rebuild cleanly so re-running the script is always idempotent
    db_path = settings.database_path
    if db_path.exists():
        db_path.unlink()

    print(f"[sqlite] Writing {db_path.relative_to(PROJECT_ROOT)}...")
    conn = get_connection(db_path)
    try:
        create_schema(conn)
        with conn:
            conn.executemany(
                """
                INSERT INTO players (
                    player_id, name, unique_name, cricinfo_id, batting_hand, bowler_type
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                player_rows,
            )
            conn.executemany(
                """
                INSERT INTO matches (
                    match_id, season, match_date, year, city, venue,
                    team1, team2, toss_winner, toss_decision, winner,
                    eliminator, outcome_result, win_by_runs, win_by_wickets,
                    player_of_match, stage, match_number, overs_per_side
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                match_rows,
            )
            conn.executemany(
                """
                INSERT INTO deliveries (
                    match_id, innings_number, is_super_over,
                    batting_team, bowling_team, over_number, phase, ball_in_over,
                    batter, batter_id, bowler, bowler_id, non_striker, non_striker_id,
                    runs_batter, runs_extras, runs_total,
                    extras_wides, extras_noballs, extras_byes, extras_legbyes, extras_penalty,
                    is_legal_delivery, is_wicket, wicket_kind,
                    player_dismissed, player_dismissed_id, fielder
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                delivery_rows,
            )
    finally:
        conn.close()

    print(
        f"[done] Loaded {len(match_rows):,} matches, "
        f"{len(delivery_rows):,} deliveries, and {len(player_rows):,} players."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download Cricsheet IPL data and load it into SQLite."
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Re-download Cricsheet files even if cached in data/raw/.",
    )
    args = parser.parse_args()
    ingest(force_download=args.force_download)


if __name__ == "__main__":
    main()
