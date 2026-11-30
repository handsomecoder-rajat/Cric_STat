"""CLI for testing the Cricket Stats LangGraph agent and inspecting generated SQL.

Usage:
    python scripts/cli.py -q "Compare Bumrah and Rabada economy in powerplay since 2020"
    python scripts/cli.py   # Interactive multi-turn mode
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from langgraph.checkpoint.memory import MemorySaver

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agent import ask_agent, build_graph  # noqa: E402
from src.config import get_settings  # noqa: E402


def _print_result(result: dict) -> None:
    """Pretty-print routing, resolved players, generated SQL, and final answer."""
    print("\n" + "=" * 70)
    print(f"Route   : {result.get('route')} ({result.get('route_reason', '')})")

    resolved = result.get("resolved_players") or {}
    if resolved:
        print(f"Players : {resolved}")

    attempts = result.get("sql_attempts") or []
    retries = result.get("retries", 0)
    sql = result.get("sql") or ""
    if sql:
        print(f"\nGenerated SQL (attempts={len(attempts)}, retries={retries}):")
        print("-" * 70)
        print(sql)
        print("-" * 70)

    sql_result = result.get("sql_result") or {}
    if sql_result:
        print(
            f"SQL Status: ok={sql_result.get('ok')} | "
            f"rows={sql_result.get('row_count')} | "
            f"time={sql_result.get('elapsed_ms')}ms"
        )
        if result.get("error"):
            print(f"Feedback  : {result.get('error')}")

    print("\nAnswer:")
    print(result.get("answer", ""))
    print("=" * 70 + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Test the Cricket Stats LangGraph agent from the command line."
    )
    parser.add_argument(
        "-q",
        "--question",
        type=str,
        default=None,
        help="Run a single question and exit.",
    )
    args = parser.parse_args()

    settings = get_settings()
    print(f"[config] Provider={settings.llm_provider} | Model={settings.llm_model}")

    try:
        graph = build_graph(checkpointer=MemorySaver())
    except Exception as exc:
        print(f"[error] Failed to initialize agent: {exc}")
        return 1

    thread_id = "cli-session"

    if args.question:
        result = ask_agent(args.question, graph=graph, thread_id=thread_id)
        _print_result(result)
        return 0

    print("Interactive Cricket Stats CLI. Type 'exit' or 'quit' to stop.\n")
    while True:
        try:
            question = input("Ask cricket question> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not question:
            continue
        if question.lower() in ("exit", "quit"):
            print("Bye!")
            break
        result = ask_agent(question, graph=graph, thread_id=thread_id)
        _print_result(result)

    return 0


if __name__ == "__main__":
    sys.exit(main())
