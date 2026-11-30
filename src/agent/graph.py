"""LangGraph StateGraph definition for the Cricket Stats Agent."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph

from src.agent.llm import extract_text, get_llm
from src.agent.prompts import (
    ANSWER_WRITER_SYSTEM_PROMPT,
    FEW_SHOT_SQL_EXAMPLES,
    ROUTER_SYSTEM_PROMPT,
    SQL_WRITER_SYSTEM_PROMPT,
)
from src.agent.state import AgentState
from src.config import get_settings
from src.tools import get_schema, resolve_player, run_sql

MAX_SQL_RETRIES = 2


def _format_history(messages: list[BaseMessage], limit: int = 6) -> str:
    """Format recent conversation messages for follow-up question context."""
    if not messages:
        return "(none)"
    recent = messages[-limit:]
    lines: list[str] = []
    for msg in recent:
        role = "User" if isinstance(msg, HumanMessage) else "Assistant"
        text = extract_text(msg)
        if text:
            lines.append(f"{role}: {text}")
    return "\n".join(lines) if lines else "(none)"


def _parse_router_json(
    raw_text: str,
) -> tuple[Literal["stats", "comparison", "out_of_scope"], str, list[str]]:
    """Parse JSON emitted by the router node, with safe fallbacks."""
    cleaned = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        cleaned = fence.group(1)
    else:
        brace = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if brace:
            cleaned = brace.group(0)

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        return "stats", "Fallback to stats due to non-JSON router output.", []

    route_val = str(data.get("route", "stats")).strip().lower()
    if route_val not in ("stats", "comparison", "out_of_scope"):
        route_val = "stats"

    reason = str(data.get("reason", "")).strip()
    players_raw = data.get("players", [])
    players = (
        [str(p).strip() for p in players_raw if str(p).strip()]
        if isinstance(players_raw, list)
        else []
    )
    return route_val, reason, players  # type: ignore[return-value]


def _extract_sql_from_text(raw_text: str) -> str:
    """Extract raw SQL from optional markdown code fences."""
    cleaned = raw_text.strip()
    fence = re.search(r"```(?:sql)?\s*(.*?)\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        return fence.group(1).strip()
    return cleaned


def _get_year_range(db_path: Path) -> tuple[int, int]:
    """Query the min and max IPL season year present in the SQLite `matches` table."""
    res = run_sql(
        "SELECT MIN(year) AS min_year, MAX(year) AS max_year FROM matches",
        db_path=db_path,
        max_rows=1,
    )
    if res.ok and res.rows:
        min_year = res.rows[0].get("min_year")
        max_year = res.rows[0].get("max_year")
        if min_year is not None and max_year is not None:
            return int(min_year), int(max_year)
    return 2008, 2026


def build_graph(
    llm: BaseChatModel | None = None,
    db_path: Path | None = None,
    max_retries: int = MAX_SQL_RETRIES,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
):
    """Build and compile the Cricket Stats LangGraph workflow."""
    model = llm or get_llm()
    resolved_db = db_path or get_settings().database_path
    schema_text = get_schema(db_path=resolved_db, sample_rows=3)
    min_year, max_year = _get_year_range(resolved_db)
    router_system_prompt = ROUTER_SYSTEM_PROMPT.format(
        min_year=min_year, max_year=max_year
    )
    sql_writer_system_prompt = SQL_WRITER_SYSTEM_PROMPT.format(
        min_year=min_year,
        max_year=max_year,
        schema=schema_text,
        few_shot_examples=FEW_SHOT_SQL_EXAMPLES,
    )

    def router_node(state: AgentState) -> dict[str, Any]:
        question = state["question"].strip()
        history_text = _format_history(state.get("messages", []))

        response = model.invoke(
            [
                SystemMessage(content=router_system_prompt),
                HumanMessage(
                    content=(
                        f"Recent conversation:\n{history_text}\n\n"
                        f"Latest user question: {question}"
                    )
                ),
            ]
        )
        route, reason, players = _parse_router_json(extract_text(response))

        # Reset per-turn SQL/resolution state so checkpointer threads never leak stale errors
        return {
            "question": question,
            "route": route,
            "route_reason": reason,
            "mentioned_players": players,
            "resolved_players": {},
            "ambiguous_players": {},
            "unmatched_players": [],
            "clarification_needed": False,
            "sql": "",
            "sql_attempts": [],
            "sql_result": None,
            "error": None,
            "retries": 0,
            "answer": "",
        }

    def player_resolver_node(state: AgentState) -> dict[str, Any]:
        mentioned = state.get("mentioned_players", [])
        resolved: dict[str, str] = {}
        ambiguous: dict[str, list[str]] = {}
        unmatched: list[str] = []

        for raw_name in mentioned:
            res = resolve_player(raw_name, db_path=resolved_db)
            if res.status == "resolved" and res.match is not None:
                resolved[raw_name] = res.match.name
            elif res.status == "ambiguous":
                ambiguous[raw_name] = [c.name for c in res.candidates]
            else:
                unmatched.append(raw_name)

        return {
            "resolved_players": resolved,
            "ambiguous_players": ambiguous,
            "unmatched_players": unmatched,
            "clarification_needed": bool(ambiguous),
        }

    def sql_writer_node(state: AgentState) -> dict[str, Any]:
        question = state["question"]
        history_text = _format_history(state.get("messages", []))
        resolved = state.get("resolved_players", {})
        unmatched = state.get("unmatched_players", [])
        prev_sql = state.get("sql", "")
        prev_error = state.get("error")
        retries = state.get("retries", 0)

        system_prompt = sql_writer_system_prompt

        user_parts = [
            f"Recent conversation:\n{history_text}",
            f"Question: {question}",
            f"Question type: {state.get('route', 'stats')}",
        ]
        if resolved:
            mapping = ", ".join(f"'{k}' -> '{v}'" for k, v in resolved.items())
            user_parts.append(f"Resolved player names (use exact right-hand values): {mapping}")
        if unmatched:
            user_parts.append(
                f"Unmatched player names (not found in `players` table): {', '.join(unmatched)}"
            )
        if prev_error and prev_sql:
            user_parts.append(
                f"Previous SQL failed or returned empty (retry {retries}/{max_retries}):\n"
                f"SQL:\n{prev_sql}\n"
                f"Feedback: {prev_error}\n"
                "Please fix the SQL query."
            )

        response = model.invoke(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content="\n\n".join(user_parts)),
            ]
        )
        sql = _extract_sql_from_text(extract_text(response))
        attempts = list(state.get("sql_attempts", []))
        attempts.append(sql)

        return {"sql": sql, "sql_attempts": attempts}

    def sql_executor_node(state: AgentState) -> dict[str, Any]:
        sql = state.get("sql", "")
        result = run_sql(sql, db_path=resolved_db, max_rows=100, timeout_seconds=5.0)
        result_dict: dict[str, Any] = {
            "ok": result.ok,
            "sql": result.sql,
            "columns": result.columns,
            "rows": result.rows,
            "row_count": result.row_count,
            "truncated": result.truncated,
            "elapsed_ms": result.elapsed_ms,
            "error": result.error,
        }

        error_msg: str | None = None
        if not result.ok:
            error_msg = result.error or "SQL execution failed."
        elif result.row_count == 0:
            error_msg = (
                "Query executed successfully but returned 0 rows. "
                "Verify player/team names, year/season filters, or whether a filtered column (like bowler_type/batting_hand) is NULL."
            )

        # Increment retry counter only when we actually intend to retry
        current_retries = state.get("retries", 0)
        next_retries = (
            current_retries + 1
            if (error_msg is not None and current_retries < max_retries)
            else current_retries
        )

        return {
            "sql": result.sql,
            "sql_result": result_dict,
            "error": error_msg,
            "retries": next_retries,
        }

    def answer_writer_node(state: AgentState) -> dict[str, Any]:
        question = state["question"]
        route = state.get("route", "stats")

        # Branch 1: Out-of-scope question (no SQL executed)
        if route == "out_of_scope":
            reason = state.get("route_reason", "")
            answer = (
                "I can only answer questions backed by the IPL ball-by-ball database "
                "(matches, deliveries, and players from Cricsheet). "
                + (f"Reason: {reason} " if reason else "")
                + "Try asking about IPL batting, bowling, team, venue, or phase stats!"
            )
            return {
                "answer": answer,
                "messages": [HumanMessage(content=question), AIMessage(content=answer)],
            }

        # Branch 2: Ambiguous player name -> ask user cleanly instead of guessing
        if state.get("clarification_needed"):
            ambiguous = state.get("ambiguous_players", {})
            lines = [
                f"I found multiple players matching **'{raw}'**: {', '.join(cands)}."
                for raw, cands in ambiguous.items()
            ]
            answer = " ".join(lines) + " Which one did you mean?"
            return {
                "answer": answer,
                "messages": [HumanMessage(content=question), AIMessage(content=answer)],
            }

        # Branch 3: Ground answer strictly in SQL result (or explain missing data/failure)
        sql = state.get("sql", "")
        sql_result = state.get("sql_result") or {}
        error = state.get("error")

        prompt_payload = {
            "question": question,
            "sql": sql,
            "sql_ok": sql_result.get("ok", False),
            "row_count": sql_result.get("row_count", 0),
            "truncated": sql_result.get("truncated", False),
            "error": error,
            "rows": sql_result.get("rows", [])[:50],
            "unmatched_players": state.get("unmatched_players", []),
        }

        response = model.invoke(
            [
                SystemMessage(content=ANSWER_WRITER_SYSTEM_PROMPT),
                HumanMessage(content=json.dumps(prompt_payload, indent=2)),
            ]
        )
        answer = extract_text(response)
        return {
            "answer": answer,
            "messages": [HumanMessage(content=question), AIMessage(content=answer)],
        }

    # --- Conditional routing functions ---
    def route_after_router(
        state: AgentState,
    ) -> Literal["player_resolver", "answer_writer"]:
        if state.get("route") == "out_of_scope":
            return "answer_writer"
        return "player_resolver"

    def route_after_resolver(
        state: AgentState,
    ) -> Literal["sql_writer", "answer_writer"]:
        if state.get("clarification_needed"):
            return "answer_writer"
        return "sql_writer"

    def route_after_executor(
        state: AgentState,
    ) -> Literal["sql_writer", "answer_writer"]:
        has_issue = state.get("error") is not None
        # `retries` was already incremented inside `sql_executor_node` when an error occurred
        # and current_retries < max_retries, up to max_retries attempts.
        # Compare number of attempts so far (`len(sql_attempts)`) against `1 + max_retries`.
        attempts = len(state.get("sql_attempts", []))
        if has_issue and attempts <= max_retries:
            return "sql_writer"
        return "answer_writer"

    # --- Assemble StateGraph ---
    graph = StateGraph(AgentState)
    graph.add_node("router", router_node)
    graph.add_node("player_resolver", player_resolver_node)
    graph.add_node("sql_writer", sql_writer_node)
    graph.add_node("sql_executor", sql_executor_node)
    graph.add_node("answer_writer", answer_writer_node)

    graph.add_edge(START, "router")
    graph.add_conditional_edges(
        "router",
        route_after_router,
        {"player_resolver": "player_resolver", "answer_writer": "answer_writer"},
    )
    graph.add_conditional_edges(
        "player_resolver",
        route_after_resolver,
        {"sql_writer": "sql_writer", "answer_writer": "answer_writer"},
    )
    graph.add_edge("sql_writer", "sql_executor")
    graph.add_conditional_edges(
        "sql_executor",
        route_after_executor,
        {"sql_writer": "sql_writer", "answer_writer": "answer_writer"},
    )
    graph.add_edge("answer_writer", END)

    return graph.compile(checkpointer=checkpointer)


def ask_agent(
    question: str,
    graph: Any | None = None,
    thread_id: str | None = None,
) -> AgentState:
    """Convenience helper to invoke the Cricket Stats Agent for one question."""
    compiled = graph or build_graph()
    config: dict[str, Any] = {}
    if thread_id:
        config = {"configurable": {"thread_id": thread_id}}
    return compiled.invoke({"question": question}, config=config)
