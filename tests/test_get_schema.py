"""Tests for `src.tools.schema_inspector`."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.tools.schema_inspector import get_schema


def test_get_schema_includes_tables_columns_rules_and_samples(sample_db: Path) -> None:
    schema = get_schema(db_path=sample_db, sample_rows=2)

    for table in ("matches", "deliveries", "players"):
        assert f"Table `{table}`" in schema

    for col in ("runs_batter", "is_legal_delivery", "phase", "batting_hand", "bowler_type"):
        assert f"`{col}`" in schema

    assert "Cricket SQL Rules (SQLite):" in schema
    assert "Example rows (`LIMIT 2`):" in schema
    assert "M Chinnaswamy Stadium" in schema
    assert "V Kohli" in schema


def test_get_schema_zero_sample_rows_omits_examples(sample_db: Path) -> None:
    schema = get_schema(db_path=sample_db, sample_rows=0)
    assert "Example rows" not in schema
    assert "Table `deliveries`" in schema


def test_get_schema_missing_db_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        get_schema(db_path=tmp_path / "missing.db")
