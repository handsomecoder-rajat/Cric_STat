"""Fuzzy player name resolver against the SQLite `players` table."""

from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Literal

from src.config import get_settings
from src.db import get_connection


@dataclass(frozen=True)
class PlayerMatch:
    """A candidate player matched from the `players` table."""

    player_id: str
    name: str
    unique_name: str
    score: float


@dataclass(frozen=True)
class ResolvePlayerResult:
    """Outcome of resolving a natural-language player name."""

    query: str
    status: Literal["resolved", "ambiguous", "not_found"]
    match: PlayerMatch | None
    candidates: list[PlayerMatch]
    message: str


def _tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens (strips punctuation/parentheses)."""
    return re.findall(r"[a-z0-9]+", text.lower())


def _first_initial_matches(first_query_token: str, candidate_tokens: list[str]) -> bool:
    """Check if a query first name (e.g. 'virat') matches player initials (e.g. 'v' or 'vk')."""
    if len(candidate_tokens) < 2:
        return False
    lead = candidate_tokens[0]
    # Exact token match (e.g. 'shubman' == 'shubman') or initial prefix ('v' == 'virat'[0])
    return lead == first_query_token or (
        len(lead) <= 3 and lead.startswith(first_query_token[0])
    )


def _fuzzy_score(query: str, candidate_name: str) -> float:
    """Return best SequenceMatcher ratio across full name or individual name tokens."""
    q_norm = " ".join(_tokenize(query))
    c_norm = " ".join(_tokenize(candidate_name))
    if not q_norm or not c_norm:
        return 0.0

    best = SequenceMatcher(None, q_norm, c_norm).ratio()
    q_tokens = _tokenize(query)
    c_tokens = _tokenize(candidate_name)

    # Compare single-token or surname queries directly against each name token
    target_q = q_tokens[-1] if q_tokens else q_norm
    for tok in c_tokens:
        if len(tok) >= 3:
            ratio = SequenceMatcher(None, target_q, tok).ratio()
            # Slightly penalize partial-token match relative to full-name match
            best = max(best, round(ratio * 0.95, 4))

    # Bonus if multi-token query's first initial agrees with candidate's leading initial
    if len(q_tokens) >= 2 and _first_initial_matches(q_tokens[0], c_tokens):
        best = min(1.0, round(best + 0.04, 4))

    return round(best, 4)


def resolve_player(
    query: str,
    db_path: Path | None = None,
    fuzzy_threshold: float = 0.72,
    max_candidates: int = 10,
) -> ResolvePlayerResult:
    """Resolve a user-supplied player name (e.g. 'Kohli', 'Dhoni') to `players.name`.

    Matching order:
    1. Exact case-insensitive match on `name` or `unique_name`
    2. Exact token / surname match (narrowed by first-name initial when provided)
    3. Fuzzy similarity fallback (`difflib.SequenceMatcher`)

    Returns `status="ambiguous"` with candidate options whenever multiple players
    match equally well so the caller/agent can ask the user to clarify.
    """
    cleaned = query.strip()
    if not cleaned:
        return ResolvePlayerResult(
            query=query,
            status="not_found",
            match=None,
            candidates=[],
            message="Please provide a non-empty player name.",
        )

    resolved_db = db_path or get_settings().database_path
    if not resolved_db.exists():
        raise FileNotFoundError(f"Database not found at {resolved_db}")

    conn = get_connection(resolved_db, read_only=True)
    try:
        rows = conn.execute(
            "SELECT player_id, name, COALESCE(unique_name, name) AS unique_name "
            "FROM players ORDER BY name ASC"
        ).fetchall()
    finally:
        conn.close()

    q_lower = cleaned.lower()

    # 1. Exact case-insensitive match on `name` or `unique_name`
    exact_matches = [
        PlayerMatch(
            player_id=r["player_id"],
            name=r["name"],
            unique_name=r["unique_name"],
            score=1.0,
        )
        for r in rows
        if r["name"].lower() == q_lower or r["unique_name"].lower() == q_lower
    ]
    if len(exact_matches) == 1:
        m = exact_matches[0]
        return ResolvePlayerResult(
            query=cleaned,
            status="resolved",
            match=m,
            candidates=[m],
            message=f"Resolved '{cleaned}' to '{m.name}'.",
        )
    if len(exact_matches) > 1:
        shown = exact_matches[:max_candidates]
        names = ", ".join(c.unique_name for c in shown)
        return ResolvePlayerResult(
            query=cleaned,
            status="ambiguous",
            match=None,
            candidates=shown,
            message=f"Multiple players match '{cleaned}': {names}. Which one did you mean?",
        )

    # 2. Exact token / surname match (e.g., 'Dhoni' -> 'MS Dhoni', 'Virat Kohli' -> 'V Kohli')
    q_tokens = _tokenize(cleaned)
    token_matches: list[tuple[PlayerMatch, bool]] = []
    if q_tokens:
        last_tok = q_tokens[-1]
        for r in rows:
            c_tokens = _tokenize(r["name"])
            if all(t in c_tokens for t in q_tokens) or last_tok in c_tokens:
                initial_hit = len(q_tokens) >= 2 and _first_initial_matches(
                    q_tokens[0], c_tokens
                )
                score = 0.98 if all(t in c_tokens for t in q_tokens) else (
                    0.95 if initial_hit else 0.90
                )
                token_matches.append(
                    (
                        PlayerMatch(
                            player_id=r["player_id"],
                            name=r["name"],
                            unique_name=r["unique_name"],
                            score=score,
                        ),
                        initial_hit or all(t in c_tokens for t in q_tokens),
                    )
                )

    if token_matches:
        # If user gave a multi-word name and some matches align on first initial, prefer those
        strong = [m for m, is_strong in token_matches if is_strong]
        chosen = strong if strong else [m for m, _ in token_matches]
        if len(chosen) == 1:
            m = chosen[0]
            return ResolvePlayerResult(
                query=cleaned,
                status="resolved",
                match=m,
                candidates=[m],
                message=f"Resolved '{cleaned}' to '{m.name}'.",
            )
        shown = chosen[:max_candidates]
        names = ", ".join(c.name for c in shown)
        extra = f" (showing {len(shown)} of {len(chosen)})" if len(chosen) > len(shown) else ""
        return ResolvePlayerResult(
            query=cleaned,
            status="ambiguous",
            match=None,
            candidates=shown,
            message=f"Multiple players match '{cleaned}'{extra}: {names}. Which one did you mean?",
        )

    # 3. Fuzzy fallback using SequenceMatcher
    scored: list[PlayerMatch] = []
    for r in rows:
        score = _fuzzy_score(cleaned, r["name"])
        if score >= fuzzy_threshold:
            scored.append(
                PlayerMatch(
                    player_id=r["player_id"],
                    name=r["name"],
                    unique_name=r["unique_name"],
                    score=score,
                )
            )

    scored.sort(key=lambda c: (-c.score, c.name))
    if not scored:
        return ResolvePlayerResult(
            query=cleaned,
            status="not_found",
            match=None,
            candidates=[],
            message=f"No player found matching '{cleaned}' in the IPL dataset.",
        )

    top_score = scored[0].score
    close_top = [c for c in scored if (top_score - c.score) <= 0.05][:max_candidates]

    if len(close_top) == 1:
        m = close_top[0]
        return ResolvePlayerResult(
            query=cleaned,
            status="resolved",
            match=m,
            candidates=[m],
            message=f"Resolved '{cleaned}' to '{m.name}' (similarity {m.score:.2f}).",
        )

    names = ", ".join(c.name for c in close_top)
    return ResolvePlayerResult(
        query=cleaned,
        status="ambiguous",
        match=None,
        candidates=close_top,
        message=f"Multiple close matches for '{cleaned}': {names}. Which one did you mean?",
    )
