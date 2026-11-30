"""Tests for Phase 5 evaluation dataset integrity, grading, and rate-limit retries."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from eval.run_eval import (
    CATEGORIES,
    DEFAULT_QUESTIONS_PATH,
    invoke_with_rate_limit_retry,
    run_evaluation,
    summarize_group,
)
from src.agent import build_graph
from src.config import get_settings
from src.tools import resolve_player, run_sql


class _EvalFakeLLM(BaseChatModel):
    responses: list[str]
    idx: int = 0
    fail_once_429: bool = False
    _failed_429: bool = False

    @property
    def _llm_type(self) -> str:
        return "eval-fake"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        if self.fail_once_429 and not self._failed_429:
            self._failed_429 = True
            raise RuntimeError("429 RESOURCE_EXHAUSTED: Please retry in 0.01s.")
        text = self.responses[self.idx]
        self.idx += 1
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])


def test_questions_json_covers_all_5_categories() -> None:
    items = json.loads(DEFAULT_QUESTIONS_PATH.read_text(encoding="utf-8"))
    assert len(items) == 25
    ids = [item["id"] for item in items]
    assert len(set(ids)) == 25

    cats = {item["category"] for item in items}
    assert cats == set(CATEGORIES)

    for item in items:
        assert item["type"] in {"stats", "comparison", "ambiguous", "out_of_scope"}
        if item["category"] in {"easy", "medium", "hard"}:
            assert item["reference_sql"]
        else:
            assert item["reference_sql"] is None


def test_live_db_reference_sql_and_ambiguous_terms() -> None:
    db_path = get_settings().database_path
    if not db_path.exists():
        pytest.skip("Real data/cricket.db not generated yet.")

    items = json.loads(DEFAULT_QUESTIONS_PATH.read_text(encoding="utf-8"))
    for item in items:
        if item.get("reference_sql"):
            res = run_sql(item["reference_sql"], db_path=db_path)
            assert res.ok is True, f"{item['id']} failed: {res.error}"
            assert res.row_count >= 1, f"{item['id']} returned 0 rows"
        if item["category"] == "ambiguous":
            term = item["expected_ambiguous_term"]
            r = resolve_player(term, db_path=db_path)
            assert r.status == "ambiguous", f"{item['id']} term {term!r} not ambiguous"


def test_rate_limit_429_retries_gracefully(sample_db: Path) -> None:
    fake_llm = _EvalFakeLLM(
        fail_once_429=True,
        responses=[
            json.dumps({"route": "out_of_scope", "reason": "Weather.", "players": []}),
        ],
    )
    graph = build_graph(llm=fake_llm, db_path=sample_db)
    with patch("eval.run_eval.time.sleep") as mock_sleep:
        state, latency = invoke_with_rate_limit_retry("What is the weather?", graph)

    assert mock_sleep.called
    assert state["route"] == "out_of_scope"
    assert latency >= 0.0


def test_eval_runner_execution_grading_across_categories(
    sample_db: Path, tmp_path: Path
) -> None:
    questions = [
        {
            "id": "T01",
            "question": "How many runs did Virat Kohli score?",
            "category": "easy",
            "type": "stats",
            "expected_route": "stats",
            "expected_strings": [],
            "reference_sql": "SELECT SUM(runs_batter) AS runs FROM deliveries WHERE batter = 'V Kohli';",
        },
        {
            "id": "T02",
            "question": "Compare Dhoni and Kohli runs",
            "category": "medium",
            "type": "comparison",
            "expected_route": "comparison",
            "expected_strings": ["MS Dhoni", "V Kohli"],
            "reference_sql": "SELECT batter, SUM(runs_batter) AS runs FROM deliveries WHERE batter IN ('MS Dhoni', 'V Kohli') GROUP BY batter;",
        },
        {
            "id": "T03",
            "question": "How many runs did Kohli score?",
            "category": "ambiguous",
            "type": "ambiguous",
            "expected_route": "stats",
            "expected_ambiguous_term": "Kohli",
            "expected_strings": ["T Kohli", "V Kohli"],
            "reference_sql": None,
        },
        {
            "id": "T04",
            "question": "What is the weather?",
            "category": "out_of_scope",
            "type": "out_of_scope",
            "expected_route": "out_of_scope",
            "expected_strings": [],
            "reference_sql": None,
        },
    ]
    q_file = tmp_path / "q.json"
    out_file = tmp_path / "results.md"
    q_file.write_text(json.dumps(questions), encoding="utf-8")

    fake_llm = _EvalFakeLLM(
        responses=[
            # T01 (easy): direct pass
            json.dumps({"route": "stats", "reason": "Stats.", "players": ["Virat Kohli"]}),
            "SELECT SUM(runs_batter) AS runs FROM deliveries WHERE batter = 'V Kohli';",
            "V Kohli scored 4 runs.",
            # T02 (medium): fails once -> retries -> passes
            json.dumps({"route": "comparison", "reason": "Compare.", "players": ["Dhoni", "Virat Kohli"]}),
            "SELECT bad_col FROM deliveries;",
            "SELECT batter, SUM(runs_batter) AS runs FROM deliveries WHERE batter IN ('MS Dhoni', 'V Kohli') GROUP BY batter;",
            "MS Dhoni scored 6 runs and V Kohli scored 4 runs.",
            # T03 (ambiguous): clarification triggered before SQL
            json.dumps({"route": "stats", "reason": "Stats.", "players": ["Kohli"]}),
            # T04 (out_of_scope): polite refusal
            json.dumps({"route": "out_of_scope", "reason": "Weather.", "players": []}),
        ]
    )

    graph = build_graph(llm=fake_llm, db_path=sample_db)
    results, report = run_evaluation(
        questions_path=q_file,
        output_path=out_file,
        delay_seconds=0.0,
        graph=graph,
        db_path=sample_db,
        provider_label="fake",
        model_label="scripted",
    )

    assert out_file.exists()
    overall = summarize_group(results)
    assert overall["count"] == 4
    assert overall["passed"] == 4
    assert overall["accuracy_pct"] == 100.0
    assert overall["retried"] == 1
    assert "## Results by Category" in report
    assert "`ambiguous`" in report
    assert "`out_of_scope`" in report
