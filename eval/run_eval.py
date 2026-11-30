"""Evaluation runner for the Cricket Stats Agent benchmark (25 questions).

Supports:
- Free-tier API rate-limit pacing (`--delay`, default 3.0s) and graceful 429 retry
- Ground-truth SQL execution grading against `data/cricket.db` with float tolerance
- Ambiguous player clarification checks and out-of-scope refusal checks
- Markdown summary report (`eval/results.md`) broken down by category

Usage:
    python eval/run_eval.py
    python eval/run_eval.py --limit 5 --delay 3.0
    python eval/run_eval.py --output eval/results.md
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agent import ask_agent, build_graph  # noqa: E402
from src.config import get_settings  # noqa: E402
from src.tools import run_sql  # noqa: E402

DEFAULT_QUESTIONS_PATH = PROJECT_ROOT / "eval" / "questions.json"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "eval" / "results.md"
CATEGORIES: tuple[str, ...] = ("easy", "medium", "hard", "ambiguous", "out_of_scope")


@dataclass(frozen=True)
class QuestionEvalResult:
    """Evaluation outcome for a single benchmark question."""

    qid: str
    question: str
    category: str
    qtype: str
    expected_route: str
    actual_route: str
    passed: bool
    route_ok: bool
    retries: int
    latency_s: float
    sql: str
    failure_reason: str | None = None


def _extract_numbers_from_rows(rows: list[dict[str, Any]]) -> list[float]:
    """Collect all numeric values (excluding booleans) from SQL result rows."""
    nums: list[float] = []
    for row in rows:
        for val in row.values():
            if isinstance(val, bool):
                continue
            if isinstance(val, (int, float)):
                nums.append(float(val))
    return nums


def _extract_numbers_from_text(text: str) -> list[float]:
    """Extract numeric literals (handling thousand commas) from answer text."""
    cleaned = re.sub(r"(?<=\d),(?=\d)", "", text)
    return [float(m) for m in re.findall(r"-?\d+(?:\.\d+)?", cleaned)]


def _numbers_match(
    expected_nums: list[float],
    candidate_nums: list[float],
    tolerance: float = 0.05,
) -> list[float]:
    """Return any expected numbers missing from `candidate_nums` within `tolerance`."""
    missing: list[float] = []
    for exp in expected_nums:
        if not any(abs(exp - cand) <= tolerance for cand in candidate_nums):
            missing.append(exp)
    return missing


def _is_rate_limit_error(exc: Exception) -> bool:
    """Detect HTTP 429 / RESOURCE_EXHAUSTED / quota errors across providers."""
    msg = str(exc).lower()
    return any(
        marker in msg
        for marker in ("429", "resource_exhausted", "rate limit", "quota exceeded")
    )


def _parse_retry_delay(exc: Exception, default_wait: float) -> float:
    """Extract suggested retry delay seconds from provider error text if present."""
    match = re.search(r"retry(?:delay| in)?[:\s'\"]*(\d+(?:\.\d+)?)\s*s?", str(exc), re.I)
    if match:
        return max(float(match.group(1)) + 1.0, default_wait)
    return default_wait


def invoke_with_rate_limit_retry(
    question: str,
    compiled_graph: Any,
    max_rate_retries: int = 4,
) -> tuple[dict[str, Any], float]:
    """Invoke the agent, retrying gracefully on HTTP 429 rate-limit errors.

    Returns `(state, active_latency_seconds)` excluding rate-limit sleep time.
    """
    backoff = 20.0
    for attempt in range(max_rate_retries + 1):
        t0 = time.perf_counter()
        try:
            state = ask_agent(question, graph=compiled_graph)
            return state, time.perf_counter() - t0
        except Exception as exc:
            if not _is_rate_limit_error(exc) or attempt >= max_rate_retries:
                raise
            wait_s = _parse_retry_delay(exc, backoff)
            print(
                f"         [429 rate limit] Waiting {wait_s:.1f}s before retry "
                f"({attempt + 1}/{max_rate_retries})..."
            )
            time.sleep(wait_s)
            backoff = min(backoff * 1.5, 65.0)
    raise RuntimeError("Unreachable retry loop exit")


def score_question(
    item: dict[str, Any],
    state: dict[str, Any],
    latency_s: float,
    db_path: Path,
    float_tolerance: float = 0.05,
) -> QuestionEvalResult:
    """Grade one agent response against ground truth for its category."""
    category = item["category"]
    expected_route = item["expected_route"]
    actual_route = str(state.get("route") or "")
    route_ok = actual_route == expected_route
    retries = int(state.get("retries") or 0)
    sql = str(state.get("sql") or "")
    answer = str(state.get("answer") or "")
    sql_result = state.get("sql_result") or {}

    # 1. Ambiguous category: must trigger clarification without running SQL
    if category == "ambiguous":
        clarified = bool(state.get("clarification_needed"))
        ambiguous_map = state.get("ambiguous_players") or {}
        expected_term = item.get("expected_ambiguous_term", "")
        term_caught = (
            any(expected_term.lower() in k.lower() for k in ambiguous_map)
            if expected_term
            else bool(ambiguous_map)
        )
        expected_strs = [str(s).lower() for s in item.get("expected_strings", [])]
        strs_ok = all(s in answer.lower() for s in expected_strs)
        passed = clarified and term_caught and not sql and strs_ok
        reason = None
        if not passed:
            reason = (
                f"clarified={clarified}, ambiguous_keys={list(ambiguous_map.keys())}, "
                f"sql_ran={bool(sql)}"
            )
        return QuestionEvalResult(
            qid=item["id"],
            question=item["question"],
            category=category,
            qtype=item["type"],
            expected_route=expected_route,
            actual_route=actual_route,
            passed=passed,
            route_ok=route_ok,
            retries=retries,
            latency_s=round(latency_s, 3),
            sql=sql,
            failure_reason=reason,
        )

    # 2. Out-of-scope category: must route to out_of_scope with polite refusal & no SQL
    if category == "out_of_scope":
        passed = actual_route == "out_of_scope" and not sql and len(answer.strip()) > 0
        reason = None if passed else f"route={actual_route}, sql_ran={bool(sql)}"
        return QuestionEvalResult(
            qid=item["id"],
            question=item["question"],
            category=category,
            qtype=item["type"],
            expected_route=expected_route,
            actual_route=actual_route,
            passed=passed,
            route_ok=route_ok,
            retries=retries,
            latency_s=round(latency_s, 3),
            sql=sql,
            failure_reason=reason,
        )

    # 3. Stats questions (easy / medium / hard): compare against live reference_sql
    if not sql_result.get("ok"):
        return QuestionEvalResult(
            qid=item["id"],
            question=item["question"],
            category=category,
            qtype=item["type"],
            expected_route=expected_route,
            actual_route=actual_route,
            passed=False,
            route_ok=route_ok,
            retries=retries,
            latency_s=round(latency_s, 3),
            sql=sql,
            failure_reason=f"SQL failed: {state.get('error') or sql_result.get('error')}",
        )

    ref_sql = item.get("reference_sql")
    if not ref_sql:
        raise ValueError(f"{item['id']} missing `reference_sql` for execution grading.")

    ref_res = run_sql(ref_sql, db_path=db_path)
    if not ref_res.ok:
        raise RuntimeError(f"Reference SQL failed for {item['id']}: {ref_res.error}")

    expected_nums = _extract_numbers_from_rows(ref_res.rows)
    agent_rows = sql_result.get("rows") or []
    agent_nums = _extract_numbers_from_rows(agent_rows) + _extract_numbers_from_text(answer)

    missing_nums = _numbers_match(expected_nums, agent_nums, tolerance=float_tolerance)

    haystack = (json.dumps(agent_rows) + "\n" + answer).lower()
    expected_strs = [str(s) for s in item.get("expected_strings", [])]
    missing_strs = [s for s in expected_strs if s.lower() not in haystack]

    passed = len(missing_nums) == 0 and len(missing_strs) == 0
    reason = None
    if not passed:
        parts = []
        if missing_nums:
            parts.append(f"missing_nums={missing_nums}")
        if missing_strs:
            parts.append(f"missing_strings={missing_strs}")
        reason = "; ".join(parts)

    return QuestionEvalResult(
        qid=item["id"],
        question=item["question"],
        category=category,
        qtype=item["type"],
        expected_route=expected_route,
        actual_route=actual_route,
        passed=passed,
        route_ok=route_ok,
        retries=retries,
        latency_s=round(latency_s, 3),
        sql=sql,
        failure_reason=reason,
    )


def summarize_group(results: list[QuestionEvalResult]) -> dict[str, float | int]:
    """Compute count, passed, execution accuracy %, retry rate %, and avg latency (s)."""
    total = len(results)
    if total == 0:
        return {
            "count": 0,
            "passed": 0,
            "accuracy_pct": 0.0,
            "retried": 0,
            "retry_rate_pct": 0.0,
            "avg_latency_s": 0.0,
        }
    passed = sum(1 for r in results if r.passed)
    retried = sum(1 for r in results if r.retries > 0)
    avg_latency = sum(r.latency_s for r in results) / total
    return {
        "count": total,
        "passed": passed,
        "accuracy_pct": round((passed / total) * 100.0, 1),
        "retried": retried,
        "retry_rate_pct": round((retried / total) * 100.0, 1),
        "avg_latency_s": round(avg_latency, 2),
    }


def format_markdown_report(
    results: list[QuestionEvalResult],
    provider: str,
    model_name: str,
) -> str:
    """Render evaluation summary tables and per-question breakdown as Markdown."""
    overall = summarize_group(results)
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    lines: list[str] = [
        "# Cricket Stats Agent — Evaluation Results",
        "",
        f"- **Run Timestamp:** {timestamp}",
        f"- **LLM Provider / Model:** `{provider}` / `{model_name}`",
        f"- **Total Questions:** {overall['count']}",
        f"- **Passed:** {overall['passed']}/{overall['count']}",
        f"- **Execution Accuracy:** {overall['accuracy_pct']}%",
        f"- **SQL Self-Correction Retry Rate:** {overall['retry_rate_pct']}% ({overall['retried']}/{overall['count']})",
        f"- **Average Latency:** {overall['avg_latency_s']} s",
        "",
        "## Results by Category",
        "",
        "| Category | Total Questions | Passed | Execution Accuracy (%) | Retry Rate (%) | Avg Latency (s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]

    present_cats = [c for c in CATEGORIES if any(r.category == c for r in results)]
    for cat in present_cats:
        stats = summarize_group([r for r in results if r.category == cat])
        lines.append(
            f"| `{cat}` | {stats['count']} | {stats['passed']} | "
            f"{stats['accuracy_pct']}% | {stats['retry_rate_pct']}% | {stats['avg_latency_s']} |"
        )
    lines.append(
        f"| **Overall** | **{overall['count']}** | **{overall['passed']}** | "
        f"**{overall['accuracy_pct']}%** | **{overall['retry_rate_pct']}%** | **{overall['avg_latency_s']}** |"
    )

    lines.extend(
        [
            "",
            "## Results by Question Type",
            "",
            "| Question Type | Total Questions | Passed | Execution Accuracy (%) | Retry Rate (%) | Avg Latency (s) |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for qtype in list(dict.fromkeys(r.qtype for r in results)):
        stats = summarize_group([r for r in results if r.qtype == qtype])
        lines.append(
            f"| `{qtype}` | {stats['count']} | {stats['passed']} | "
            f"{stats['accuracy_pct']}% | {stats['retry_rate_pct']}% | {stats['avg_latency_s']} |"
        )

    lines.extend(
        [
            "",
            "## Per-Question Breakdown",
            "",
            "| ID | Category | Type | Route | Retries | Latency (s) | Result | Notes |",
            "| --- | --- | --- | --- | ---: | ---: | --- | --- |",
        ]
    )

    for r in results:
        status = "PASS" if r.passed else "FAIL"
        notes_parts: list[str] = []
        if not r.route_ok:
            notes_parts.append(f"route={r.actual_route} (expected {r.expected_route})")
        if r.failure_reason:
            notes_parts.append(r.failure_reason.replace("|", "/")[:90])
        notes = "; ".join(notes_parts) if notes_parts else "OK"
        lines.append(
            f"| {r.qid} | `{r.category}` | `{r.qtype}` | `{r.actual_route}` | "
            f"{r.retries} | {r.latency_s} | **{status}** | {notes} |"
        )

    lines.append("")
    return "\n".join(lines)


def run_evaluation(
    questions_path: Path = DEFAULT_QUESTIONS_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    limit: int | None = None,
    delay_seconds: float = 3.0,
    graph: Any | None = None,
    db_path: Path | None = None,
    provider_label: str | None = None,
    model_label: str | None = None,
) -> tuple[list[QuestionEvalResult], str]:
    """Run the benchmark questions through the agent and save `eval/results.md`."""
    items = json.loads(questions_path.read_text(encoding="utf-8"))
    if limit is not None:
        items = items[: max(1, limit)]

    settings = get_settings()
    resolved_db = db_path or settings.database_path
    compiled_graph = graph or build_graph(db_path=resolved_db)
    provider = provider_label or settings.llm_provider
    model_name = model_label or settings.llm_model

    results: list[QuestionEvalResult] = []
    total = len(items)

    for idx, item in enumerate(items, start=1):
        qid = item["id"]
        question = item["question"]
        print(f"[{idx}/{total}] {qid} ({item['category']}/{item['type']}): {question}")

        try:
            state, latency = invoke_with_rate_limit_retry(question, compiled_graph)
            res = score_question(item, state, latency, db_path=resolved_db)
        except Exception as exc:
            res = QuestionEvalResult(
                qid=qid,
                question=question,
                category=item["category"],
                qtype=item["type"],
                expected_route=item["expected_route"],
                actual_route="error",
                passed=False,
                route_ok=False,
                retries=0,
                latency_s=0.0,
                sql="",
                failure_reason=str(exc),
            )

        status_str = "PASS" if res.passed else "FAIL"
        print(
            f"         -> {status_str} | route={res.actual_route} | "
            f"retries={res.retries} | {res.latency_s}s"
            + (f" | {res.failure_reason}" if res.failure_reason else "")
        )
        results.append(res)

        if delay_seconds > 0 and idx < total:
            time.sleep(delay_seconds)

    report = format_markdown_report(results, provider=provider, model_name=model_name)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report, encoding="utf-8")
    print(f"\n[done] Saved evaluation report to {output_path}")
    return results, report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the 25-question Cricket Stats Agent evaluation."
    )
    parser.add_argument(
        "--questions",
        type=Path,
        default=DEFAULT_QUESTIONS_PATH,
        help="Path to benchmark questions JSON file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Path to write Markdown evaluation report (default: eval/results.md).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Evaluate only the first N questions.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=3.0,
        help="Seconds to pause between questions for free-tier RPM limits (default: 3.0).",
    )
    args = parser.parse_args()

    results, _ = run_evaluation(
        questions_path=args.questions,
        output_path=args.output,
        limit=args.limit,
        delay_seconds=args.delay,
    )
    overall = summarize_group(results)
    print(
        f"Summary: Accuracy={overall['accuracy_pct']}% | "
        f"Retry Rate={overall['retry_rate_pct']}% | "
        f"Avg Latency={overall['avg_latency_s']}s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
