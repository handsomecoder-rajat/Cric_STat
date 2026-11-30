"""Deterministic Plotly chart builder for tabular SQL results."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Columns representing time/sequence axes suited for line charts
TIME_COLUMNS: tuple[str, ...] = ("year", "season", "match_date", "over_number")

# Columns that are identifiers rather than plottable metrics
ID_COLUMNS: set[str] = {
    "id",
    "match_id",
    "player_id",
    "batter_id",
    "bowler_id",
    "non_striker_id",
    "player_dismissed_id",
    "cricinfo_id",
    "innings_number",
    "match_number",
    "is_super_over",
    "is_legal_delivery",
    "is_wicket",
}

# Preferred order when selecting the primary y-axis metric
METRIC_PRIORITY: tuple[str, ...] = (
    "economy",
    "strike_rate",
    "average",
    "batting_average",
    "bowling_average",
    "runs",
    "total_runs",
    "wickets",
    "wins",
    "matches",
    "innings",
    "runs_conceded",
    "sixes",
    "fours",
)


def _pick_metric_column(numeric_cols: list[str]) -> str | None:
    """Choose the most informative numeric metric column for charting."""
    candidates = [c for c in numeric_cols if c.lower() not in ID_COLUMNS]
    if not candidates:
        return None
    lower_map = {c.lower(): c for c in candidates}
    for preferred in METRIC_PRIORITY:
        if preferred in lower_map:
            return lower_map[preferred]
    return candidates[0]


def _human_label(col: str) -> str:
    """Convert snake_case column name to a clean axis title."""
    return col.replace("_", " ").strip().title()


def build_chart(
    rows: list[dict[str, Any]],
    columns: list[str] | None = None,
    question: str = "",
) -> go.Figure | None:
    """Auto-generate a Plotly chart when the SQL result suits a comparison or trend.

    Returns `None` for single-row answers, empty results, or non-chartable tables.
    """
    if not rows or len(rows) < 2 or len(rows) > 30:
        return None

    df = pd.DataFrame(rows, columns=columns if columns else None)
    if df.shape[1] < 2:
        return None

    numeric_cols = [
        c
        for c in df.columns
        if pd.api.types.is_numeric_dtype(df[c]) and c.lower() not in ID_COLUMNS
    ]
    if not numeric_cols:
        return None

    lower_cols = {c.lower(): c for c in df.columns}

    # 1. Trend chart: time/over column + metric (optionally grouped by player/team)
    time_col = next((lower_cols[t] for t in TIME_COLUMNS if t in lower_cols), None)
    if time_col is not None:
        metric_candidates = [c for c in numeric_cols if c != time_col]
        metric_col = _pick_metric_column(metric_candidates)
        if metric_col is not None:
            cat_cols = [
                c
                for c in df.columns
                if c not in (time_col, metric_col)
                and not pd.api.types.is_numeric_dtype(df[c])
                and c.lower() not in ID_COLUMNS
            ]
            color_col = None
            if cat_cols and 2 <= df[cat_cols[0]].nunique() <= 6:
                color_col = cat_cols[0]

            df_sorted = df.sort_values(by=time_col)
            fig = px.line(
                df_sorted,
                x=time_col,
                y=metric_col,
                color=color_col,
                markers=True,
                title=question if len(question) <= 70 else f"{_human_label(metric_col)} over {_human_label(time_col)}",
                labels={
                    time_col: _human_label(time_col),
                    metric_col: _human_label(metric_col),
                },
                template="plotly_white",
            )
            fig.update_layout(height=380, margin=dict(l=20, r=20, t=50, b=20))
            return fig

    # 2. Categorical comparison chart (players, teams, phases, venues)
    cat_cols = [
        c
        for c in df.columns
        if not pd.api.types.is_numeric_dtype(df[c]) and c.lower() not in ID_COLUMNS
    ]
    metric_col = _pick_metric_column(numeric_cols)
    if not cat_cols or metric_col is None:
        return None

    cat_col = cat_cols[0]
    if df[cat_col].nunique() < 2:
        return None

    title = (
        question
        if (question and len(question) <= 70)
        else f"{_human_label(metric_col)} by {_human_label(cat_col)}"
    )

    # Use horizontal bars when there are many categories so labels remain readable
    if len(df) > 6:
        df_plot = df.sort_values(by=metric_col, ascending=True)
        fig = px.bar(
            df_plot,
            x=metric_col,
            y=cat_col,
            orientation="h",
            text=metric_col,
            title=title,
            labels={
                cat_col: _human_label(cat_col),
                metric_col: _human_label(metric_col),
            },
            template="plotly_white",
        )
    else:
        fig = px.bar(
            df,
            x=cat_col,
            y=metric_col,
            color=cat_col,
            text=metric_col,
            title=title,
            labels={
                cat_col: _human_label(cat_col),
                metric_col: _human_label(metric_col),
            },
            template="plotly_white",
        )
        fig.update_layout(showlegend=False)

    fig.update_traces(textposition="outside")
    fig.update_layout(height=380, margin=dict(l=20, r=20, t=50, b=30))
    return fig
