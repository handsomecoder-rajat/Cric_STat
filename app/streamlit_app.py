"""Streamlit UI for the Cricket Stats Agent with SQL inspector, charts, and memory.

Run with:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
import uuid
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from langgraph.checkpoint.memory import MemorySaver

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.charts import build_chart  # noqa: E402
from src.agent import ask_agent, build_graph  # noqa: E402
from src.config import get_settings  # noqa: E402
from src.db import get_connection  # noqa: E402

SAMPLE_QUESTIONS: list[str] = [
    "Compare Bumrah and Rabada's economy in the powerplay since 2020",
    "What about in the death overs?",
    "Top 5 run scorers in IPL 2024",
    "How does Virat Kohli perform in death overs?",
    "Show MS Dhoni's IPL runs by year",
]


@st.cache_resource
def _get_agent(provider: str, model: str, db_path_str: str):
    """Cache the compiled LangGraph workflow and MemorySaver across reruns."""
    checkpointer = MemorySaver()
    return build_graph(checkpointer=checkpointer)


@st.cache_data(ttl=300)
def _get_db_summary(db_path_str: str) -> dict[str, int | str] | None:
    """Fetch lightweight DB row counts for the sidebar status card."""
    db_path = Path(db_path_str)
    if not db_path.exists():
        return None
    conn = get_connection(db_path, read_only=True)
    try:
        matches = conn.execute("SELECT COUNT(*) FROM matches").fetchone()[0]
        deliveries = conn.execute("SELECT COUNT(*) FROM deliveries").fetchone()[0]
        players = conn.execute("SELECT COUNT(*) FROM players").fetchone()[0]
        span = conn.execute(
            "SELECT MIN(year), MAX(year) FROM matches"
        ).fetchone()
        return {
            "matches": matches,
            "deliveries": deliveries,
            "players": players,
            "years": f"{span[0]}–{span[1]}",
        }
    finally:
        conn.close()


def _init_session_state() -> None:
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = str(uuid.uuid4())
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "queued_question" not in st.session_state:
        st.session_state.queued_question = None


def _render_assistant_extras(entry: dict[str, Any], chart_key: str) -> None:
    """Render the SQL expander, result DataFrame, and optional Plotly chart."""
    sql = entry.get("sql") or ""
    sql_result = entry.get("sql_result") or {}
    rows = sql_result.get("rows") or []
    columns = sql_result.get("columns") or []

    if sql:
        retries = entry.get("retries", 0)
        label = "View Generated SQL"
        if retries > 0:
            label += f" (self-corrected: {retries} retry)"
        with st.expander(label, expanded=False):
            meta_parts = [
                f"Route: `{entry.get('route', 'unknown')}`",
                f"Rows: `{sql_result.get('row_count', 0)}`",
                f"Time: `{sql_result.get('elapsed_ms', 0)} ms`",
            ]
            resolved = entry.get("resolved_players") or {}
            if resolved:
                resolved_str = ", ".join(f"{k} -> {v}" for k, v in resolved.items())
                meta_parts.append(f"Players: `{resolved_str}`")
            st.markdown(" | ".join(meta_parts))
            st.code(sql, language="sql")
            if entry.get("error"):
                st.warning(entry["error"])

    if rows:
        df = pd.DataFrame(rows, columns=columns if columns else None)
        st.dataframe(df, width="stretch", hide_index=True)

        fig = build_chart(rows, columns=columns, question=entry.get("question", ""))
        if fig is not None:
            st.plotly_chart(fig, width="stretch", key=chart_key)


def main() -> None:
    st.set_page_config(
        page_title="Cricket Stats Agent",
        page_icon="🏏",
        layout="wide",
    )
    _init_session_state()
    settings = get_settings()

    # --- Sidebar ---
    with st.sidebar:
        st.title("🏏 Cricket Stats Agent")
        st.caption("Plain-English IPL analytics powered by LangGraph + SQLite")

        st.markdown(
            f"**LLM:** `{settings.llm_provider}` / `{settings.llm_model}`"
        )
        db_summary = _get_db_summary(str(settings.database_path))
        if db_summary:
            st.success(
                f"DB Ready ({db_summary['years']}): "
                f"{db_summary['matches']:,} matches, "
                f"{db_summary['deliveries']:,} deliveries"
            )
        else:
            st.error(
                "Database not found. Run `python scripts/download_and_load.py` first."
            )

        if st.button("New Conversation", width="stretch"):
            st.session_state.thread_id = str(uuid.uuid4())
            st.session_state.chat_history = []
            st.rerun()

        st.divider()
        st.subheader("Try Sample Questions")
        for idx, q in enumerate(SAMPLE_QUESTIONS):
            if st.button(q, key=f"sample_{idx}", width="stretch"):
                st.session_state.queued_question = q

        st.divider()
        st.caption(
            f"Thread ID: `{st.session_state.thread_id[:8]}`  \n"
            "Data: [Cricsheet.org](https://cricsheet.org/) (ODC-By 1.0)"
        )

    st.header("Ask IPL Cricket Questions in Plain English")

    if not db_summary:
        st.stop()

    try:
        agent = _get_agent(
            settings.llm_provider, settings.llm_model, str(settings.database_path)
        )
    except Exception as exc:
        st.error(f"Could not initialize LLM ({settings.llm_provider}): {exc}")
        st.info("Check your `.env` API key configuration and refresh the page.")
        st.stop()

    # --- Render Existing Conversation ---
    for i, msg in enumerate(st.session_state.chat_history):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                _render_assistant_extras(msg, chart_key=f"chart_{i}")

    # --- Accept Chat Input or Sidebar Sample Click ---
    prompt = st.chat_input(
        "Ask about IPL players, teams, phases, or follow up (e.g. 'what about in the death overs?')"
    )
    if not prompt and st.session_state.queued_question:
        prompt = st.session_state.queued_question
        st.session_state.queued_question = None

    if prompt:
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Analyzing IPL ball-by-ball data..."):
                state = ask_agent(
                    prompt, graph=agent, thread_id=st.session_state.thread_id
                )
            answer = state.get("answer") or "No response generated."
            st.markdown(answer)

            assistant_entry: dict[str, Any] = {
                "role": "assistant",
                "content": answer,
                "question": prompt,
                "route": state.get("route"),
                "resolved_players": state.get("resolved_players"),
                "sql": state.get("sql"),
                "sql_result": state.get("sql_result"),
                "retries": state.get("retries", 0),
                "error": state.get("error"),
            }
            chart_idx = len(st.session_state.chat_history)
            _render_assistant_extras(assistant_entry, chart_key=f"chart_{chart_idx}")
            st.session_state.chat_history.append(assistant_entry)


if __name__ == "__main__":
    main()
