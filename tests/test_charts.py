"""Tests for Phase 4 Plotly auto-charting and Streamlit app compilation."""

from __future__ import annotations

import py_compile
from pathlib import Path

from app.charts import build_chart


def test_build_chart_returns_bar_for_player_comparison() -> None:
    rows = [
        {"bowler": "JJ Bumrah", "economy": 6.45, "wickets": 24},
        {"bowler": "K Rabada", "economy": 7.82, "wickets": 18},
    ]
    fig = build_chart(
        rows,
        columns=["bowler", "economy", "wickets"],
        question="Compare Bumrah and Rabada economy",
    )
    assert fig is not None
    assert fig.data[0].type == "bar"


def test_build_chart_returns_line_for_yearly_trend() -> None:
    rows = [
        {"year": 2021, "runs": 405},
        {"year": 2022, "runs": 341},
        {"year": 2023, "runs": 639},
        {"year": 2024, "runs": 741},
    ]
    fig = build_chart(
        rows,
        columns=["year", "runs"],
        question="Virat Kohli IPL runs by year",
    )
    assert fig is not None
    assert fig.data[0].type == "scatter"


def test_build_chart_returns_horizontal_bar_for_many_categories() -> None:
    rows = [{"batter": f"Batter {i}", "runs": 500 - i * 20} for i in range(10)]
    fig = build_chart(rows, columns=["batter", "runs"], question="Top 10 batters")
    assert fig is not None
    assert fig.data[0].type == "bar"
    assert fig.data[0].orientation == "h"


def test_build_chart_returns_none_for_single_row_or_empty() -> None:
    assert build_chart([], question="Empty") is None
    assert (
        build_chart([{"batter": "V Kohli", "runs": 9336}], question="Single stat")
        is None
    )


def test_streamlit_app_compiles_cleanly() -> None:
    app_file = Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py"
    py_compile.compile(str(app_file), doraise=True)
