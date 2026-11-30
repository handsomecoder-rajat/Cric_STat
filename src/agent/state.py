"""LangGraph shared state schema for the Cricket Stats Agent."""

from __future__ import annotations

from typing import Annotated, Any, Literal
from typing_extensions import TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict, total=False):
    """State passed between nodes in the Cricket Stats LangGraph workflow."""

    # Conversation history (accumulates across turns when a checkpointer is attached)
    messages: Annotated[list[AnyMessage], add_messages]

    # Current user question
    question: str

    # Router output
    route: Literal["stats", "comparison", "out_of_scope"]
    route_reason: str
    mentioned_players: list[str]

    # Player resolution output
    resolved_players: dict[str, str]
    ambiguous_players: dict[str, list[str]]
    unmatched_players: list[str]
    clarification_needed: bool

    # SQL generation & execution state
    sql: str
    sql_attempts: list[str]
    sql_result: dict[str, Any] | None
    error: str | None
    retries: int

    # Final grounded natural-language answer
    answer: str
