"""Tests for the Phase 3 LangGraph agent workflow (using a deterministic fake LLM)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import MemorySaver

from src.agent import ask_agent, build_graph


class ScriptedChatModel(BaseChatModel):
    """Deterministic fake chat model returning queued responses in sequence."""

    responses: list[str]
    calls: int = 0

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
