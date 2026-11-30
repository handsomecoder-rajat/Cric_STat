"""Tests for the Phase 3 LangGraph agent workflow (using a deterministic fake LLM)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import MemorySaver
from pydantic import Field

from src.agent import ask_agent, build_graph
from src.db import get_connection


class ScriptedChatModel(BaseChatModel):
    """Deterministic fake chat model returning queued responses in sequence."""

    responses: list[str]
    calls: int = 0
    recorded_prompts: list[list[BaseMessage]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted-fake"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        if self.calls >= len(self.responses):
            raise RuntimeError(
                f"ScriptedChatModel ran out of responses at call {self.calls}"
            )
        self.recorded_prompts.append(list(messages))
        text = self.responses[self.calls]
        self.calls += 1
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])


def test_stats_question_end_to_end(sample_db: Path) -> None:
    fake_llm = ScriptedChatModel(
        responses=[
            json.dumps(
                {
                    "route": "stats",
                    "reason": "Single batter powerplay stats.",
                    "players": ["Virat Kohli"],
                }
            ),
            "```sql\nSELECT batter, SUM(runs_batter) AS runs FROM deliveries WHERE batter = 'V Kohli' GROUP BY batter;\n```",
            "V Kohli scored 4 runs in the sample dataset.",
        ]
    )
    graph = build_graph(llm=fake_llm, db_path=sample_db)
    state = ask_agent("How many runs did Virat Kohli score?", graph=graph)

    assert state["route"] == "stats"
    assert state["resolved_players"] == {"Virat Kohli": "V Kohli"}
    assert state["sql_result"]["ok"] is True
    assert state["sql_result"]["rows"] == [{"batter": "V Kohli", "runs": 4}]
    assert state["retries"] == 0
    assert "4 runs" in state["answer"]


def test_comparison_question_resolves_multiple_players(sample_db: Path) -> None:
    fake_llm = ScriptedChatModel(
        responses=[
            json.dumps(
                {
                    "route": "comparison",
                    "reason": "Compare two bowlers.",
                    "players": ["Bumrah", "Rabada"],
                }
            ),
            "SELECT bowler, SUM(runs_batter + extras_wides + extras_noballs) AS runs_conceded "
            "FROM deliveries WHERE bowler IN ('JJ Bumrah', 'K Rabada') GROUP BY bowler ORDER BY bowler;",
            "JJ Bumrah conceded 5 runs and K Rabada conceded 6 runs.",
        ]
    )
    graph = build_graph(llm=fake_llm, db_path=sample_db)
    state = ask_agent("Compare Bumrah and Rabada runs conceded", graph=graph)

    assert state["route"] == "comparison"
    assert state["resolved_players"] == {"Bumrah": "JJ Bumrah", "Rabada": "K Rabada"}
    assert state["sql_result"]["row_count"] == 2
    assert fake_llm.calls == 3


def test_out_of_scope_short_circuits_before_sql(sample_db: Path) -> None:
    fake_llm = ScriptedChatModel(
        responses=[
            json.dumps(
                {
                    "route": "out_of_scope",
                    "reason": "Weather is unrelated to IPL stats.",
                    "players": [],
                }
            )
        ]
    )
    graph = build_graph(llm=fake_llm, db_path=sample_db)
    state = ask_agent("What is the weather in Mumbai today?", graph=graph)

    assert state["route"] == "out_of_scope"
    assert state["sql"] == ""
    assert state["sql_result"] is None
    assert "IPL ball-by-ball database" in state["answer"]
    assert fake_llm.calls == 1


def test_ambiguous_player_asks_for_clarification(sample_db: Path) -> None:
    fake_llm = ScriptedChatModel(
        responses=[
            json.dumps(
                {
                    "route": "stats",
                    "reason": "Player batting stats.",
                    "players": ["Kohli"],
                }
            )
        ]
    )
    graph = build_graph(llm=fake_llm, db_path=sample_db)
    state = ask_agent("How many runs did Kohli score?", graph=graph)

    assert state["clarification_needed"] is True
    assert set(state["ambiguous_players"]["Kohli"]) == {"T Kohli", "V Kohli"}
    assert state["sql"] == ""
    assert "Which one did you mean?" in state["answer"]
    assert fake_llm.calls == 1


def test_self_correction_loop_on_sql_error_and_empty_result(sample_db: Path) -> None:
    fake_llm = ScriptedChatModel(
        responses=[
            # 1. Router
            json.dumps(
                {
                    "route": "stats",
                    "reason": "Batter stats.",
                    "players": ["Dhoni"],
                }
            ),
            # 2. Attempt 1: bad column name -> SQL error
            "SELECT batter, SUM(nonexistent_col) FROM deliveries WHERE batter = 'MS Dhoni';",
            # 3. Attempt 2 (retry 1): valid SQL, but wrong phase -> 0 rows
            "SELECT batter, SUM(runs_batter) AS runs FROM deliveries WHERE batter = 'MS Dhoni' AND phase = 'powerplay' GROUP BY batter;",
            # 4. Attempt 3 (retry 2): corrected SQL -> succeeds
            "SELECT batter, SUM(runs_batter) AS runs FROM deliveries WHERE batter = 'MS Dhoni' AND phase = 'death' GROUP BY batter;",
            # 5. Answer writer
            "MS Dhoni scored 6 runs in death overs.",
        ]
    )
    graph = build_graph(llm=fake_llm, db_path=sample_db, max_retries=2)
    state = ask_agent("How many runs did Dhoni score in death overs?", graph=graph)

    assert len(state["sql_attempts"]) == 3
    assert state["retries"] == 2
    assert state["error"] is None
    assert state["sql_result"]["ok"] is True
    assert state["sql_result"]["rows"] == [{"batter": "MS Dhoni", "runs": 6}]
    assert "6 runs" in state["answer"]


def test_max_retries_stops_after_two_retries(sample_db: Path) -> None:
    fake_llm = ScriptedChatModel(
        responses=[
            json.dumps({"route": "stats", "reason": "Stats query.", "players": []}),
            "SELECT * FROM missing_table_1;",
            "SELECT * FROM missing_table_2;",
            "SELECT * FROM missing_table_3;",
            "I could not retrieve those stats because the query failed.",
        ]
    )
    graph = build_graph(llm=fake_llm, db_path=sample_db, max_retries=2)
    state = ask_agent("Show me something broken", graph=graph)

    assert len(state["sql_attempts"]) == 3  # 1 initial + 2 retries
    assert state["retries"] == 2
    assert state["sql_result"]["ok"] is False
    assert "could not retrieve" in state["answer"].lower()


def test_memory_saver_resets_per_turn_state(sample_db: Path) -> None:
    fake_llm = ScriptedChatModel(
        responses=[
            # Turn 1: fails all 3 attempts
            json.dumps({"route": "stats", "reason": "Stats.", "players": []}),
            "SELECT * FROM nope_1;",
            "SELECT * FROM nope_2;",
            "SELECT * FROM nope_3;",
            "Could not run turn 1.",
            # Turn 2: succeeds cleanly on first attempt (retries must reset to 0!)
            json.dumps({"route": "stats", "reason": "Stats.", "players": ["Dhoni"]}),
            "SELECT SUM(runs_batter) AS runs FROM deliveries WHERE batter = 'MS Dhoni';",
            "MS Dhoni scored 6 runs.",
        ]
    )
    graph = build_graph(
        llm=fake_llm, db_path=sample_db, max_retries=2, checkpointer=MemorySaver()
    )
    s1 = ask_agent("Bad query", graph=graph, thread_id="t1")
    assert s1["retries"] == 2

    s2 = ask_agent("What about Dhoni?", graph=graph, thread_id="t1")
    assert s2["retries"] == 0
    assert s2["error"] is None
    assert s2["sql_result"]["rows"] == [{"runs": 6}]


def test_router_and_sql_prompts_include_dynamic_year_range_through_2026(
    sample_db: Path,
) -> None:
    """Verify 2025/2026 IPL seasons from DB are injected so router ignores model cutoffs."""
    conn = get_connection(sample_db)
    try:
        with conn:
            conn.execute(
                "INSERT INTO players (player_id, name, unique_name, cricinfo_id) "
                "VALUES (?, ?, ?, ?)",
                ("c740ea83", "RM Patidar", "RM Patidar", "823703"),
            )
            conn.execute(
                "INSERT INTO matches (match_id, season, match_date, year, city, venue, team1, team2, winner) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    "202601",
                    "2026",
                    "2026-04-05",
                    2026,
                    "Bengaluru",
                    "M Chinnaswamy Stadium",
                    "Royal Challengers Bengaluru",
                    "Mumbai Indians",
                    "Royal Challengers Bengaluru",
                ),
            )
            conn.execute(
                """
                INSERT INTO deliveries (
                    match_id, innings_number, is_super_over, batting_team, bowling_team,
                    over_number, phase, ball_in_over,
                    batter, batter_id, bowler, bowler_id, non_striker, non_striker_id,
                    runs_batter, runs_extras, runs_total,
                    extras_wides, extras_noballs, extras_byes, extras_legbyes, extras_penalty,
                    is_legal_delivery, is_wicket
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "202601", 1, 0, "Royal Challengers Bengaluru", "Mumbai Indians",
                    7, "middle", 1,
                    "RM Patidar", "c740ea83", "JJ Bumrah", "462411b3", "V Kohli", "ba607b88",
                    6, 0, 6, 0, 0, 0, 0, 0, 1, 0,
                ),
            )
    finally:
        conn.close()

    fake_llm = ScriptedChatModel(
        responses=[
            json.dumps(
                {
                    "route": "stats",
                    "reason": "2026 IPL batter runs query within 2023-2026 coverage.",
                    "players": ["rajat patidar"],
                }
            ),
            "SELECT SUM(d.runs_batter) AS runs FROM deliveries d JOIN matches m ON d.match_id = m.match_id "
            "WHERE d.batter = 'RM Patidar' AND m.year = 2026 AND d.is_super_over = 0;",
            "RM Patidar scored 6 runs in IPL 2026.",
        ]
    )
    graph = build_graph(llm=fake_llm, db_path=sample_db)
    state = ask_agent("how many runs did rajat patidar scored in 2026 ipl", graph=graph)

    # Router system prompt must inject dynamic DB min..max years and override cutoff assumptions
    router_sys = fake_llm.recorded_prompts[0][0].content
    assert "2023 through 2026" in router_sys
    assert "pretraining knowledge cutoff" in router_sys

    # SQL writer system prompt must also carry the dynamic DB year coverage
    sql_sys = fake_llm.recorded_prompts[1][0].content
    assert "2023 through 2026" in sql_sys

    assert state["route"] == "stats"
    assert state["resolved_players"] == {"rajat patidar": "RM Patidar"}
    assert state["sql_result"]["rows"] == [{"runs": 6}]
    assert "6 runs" in state["answer"]
