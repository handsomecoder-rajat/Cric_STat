"""Tests for `src.tools.player_resolver`."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.config import get_settings
from src.tools.player_resolver import resolve_player


def test_exact_case_insensitive_match(sample_db: Path) -> None:
    res = resolve_player("v kohli", db_path=sample_db)
    assert res.status == "resolved"
    assert res.match is not None
    assert res.match.name == "V Kohli"
    assert res.match.player_id == "ba607b88"


@pytest.mark.parametrize(
    ("query", "expected_name"),
    [
        ("Dhoni", "MS Dhoni"),
        ("Bumrah", "JJ Bumrah"),
        ("Rabada", "K Rabada"),
    ],
)
def test_unique_surname_resolves(
    sample_db: Path, query: str, expected_name: str
) -> None:
    res = resolve_player(query, db_path=sample_db)
    assert res.status == "resolved"
    assert res.match is not None
    assert res.match.name == expected_name


def test_ambiguous_surname_returns_candidates_and_asks(sample_db: Path) -> None:
    res = resolve_player("Kohli", db_path=sample_db)
    assert res.status == "ambiguous"
    assert res.match is None
    assert {c.name for c in res.candidates} == {"T Kohli", "V Kohli"}
    assert "Which one did you mean?" in res.message


def test_full_name_disambiguates_when_first_initial_unique(sample_db: Path) -> None:
    res = resolve_player("Virat Kohli", db_path=sample_db)
    assert res.status == "resolved"
    assert res.match is not None
    assert res.match.name == "V Kohli"


def test_full_name_stays_ambiguous_when_initials_also_collide(sample_db: Path) -> None:
    res = resolve_player("Rohit Sharma", db_path=sample_db)
    assert res.status == "ambiguous"
    assert {c.name for c in res.candidates} == {"R Sharma", "RG Sharma"}


def test_fuzzy_typo_unique_and_ambiguous(sample_db: Path) -> None:
    bumrah = resolve_player("Bumra", db_path=sample_db)
    assert bumrah.status == "resolved"
    assert bumrah.match is not None
    assert bumrah.match.name == "JJ Bumrah"

    kholi = resolve_player("Kholi", db_path=sample_db)
    assert kholi.status == "ambiguous"
    assert {c.name for c in kholi.candidates} == {"T Kohli", "V Kohli"}


def test_not_found_and_empty_query(sample_db: Path) -> None:
    empty = resolve_player("   ", db_path=sample_db)
    assert empty.status == "not_found"

    missing = resolve_player("Zaphod Beeblebrox", db_path=sample_db)
    assert missing.status == "not_found"
    assert missing.candidates == []


def test_live_db_player_resolution_if_present() -> None:
    db_path = get_settings().database_path
    if not db_path.exists():
        pytest.skip("Real data/cricket.db not generated yet.")

    assert resolve_player("Dhoni", db_path=db_path).match.name == "MS Dhoni"  # type: ignore[union-attr]
    assert resolve_player("Bumrah", db_path=db_path).match.name == "JJ Bumrah"  # type: ignore[union-attr]
    assert resolve_player("Rabada", db_path=db_path).match.name == "K Rabada"  # type: ignore[union-attr]
    kohli = resolve_player("Kohli", db_path=db_path)
    assert kohli.status == "ambiguous"
    assert {"T Kohli", "V Kohli"}.issubset({c.name for c in kohli.candidates})
