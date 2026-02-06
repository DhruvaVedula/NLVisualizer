"""AI layer: select chart type and x/y columns from the user question and result schema."""

import json
import re
from typing import Any, Optional

ALLOWED_CHART_TYPES = ("bar", "line", "scatter", "histogram")


def _build_viz_prompt(question: str, column_names: list[str], sample_rows: list[tuple]) -> str:
    """Build user message for the viz-selector LLM."""
    cols = ", ".join(f'"{c}"' for c in column_names)
    lines = [
        f"User question: {question}",
        f"Result columns (use these exact names): {cols}",
    ]
    if sample_rows:
        lines.append("Sample row (first 3): " + str(sample_rows[:3]))
    return "\n".join(lines)


def _parse_viz_response(content: str) -> Optional[dict[str, Any]]:
    """Extract JSON object from model reply; return None if invalid."""
    content = content.strip()
    if "```" in content:
        match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", content, re.DOTALL)
        if match:
            content = match.group(1)
    # Find first { and match balanced braces
    start = content.find("{")
    if start == -1:
        return None
    depth = 0
    for i in range(start, len(content)):
        if content[i] == "{":
            depth += 1
        elif content[i] == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(content[start : i + 1])
                except json.JSONDecodeError:
                    return None
    return None


def _validate_selection(
    data: dict[str, Any],
    column_names: list[str],
) -> Optional[dict[str, Any]]:
    """Validate and return chart_type, x_col, y_col, title. Return None if invalid."""
    col_set = set(column_names)
    chart_type = data.get("chart_type")
    if not chart_type or chart_type not in ALLOWED_CHART_TYPES:
        return None
    x_col = data.get("x") or data.get("x_col")
    y_col = data.get("y") or data.get("y_col")
    title = data.get("title")
    if x_col is not None and x_col not in col_set:
        return None
    if y_col is not None and y_col not in col_set:
        return None
    # For histogram, y_col can be missing; for bar/line/scatter we prefer two columns when available
    if x_col is None and column_names:
        x_col = column_names[0]
    return {
        "chart_type": chart_type,
        "x_col": x_col,
        "y_col": y_col if y_col else None,
        "title": title,
    }


def select_chart(
    question: str,
    column_names: list[str],
    rows: list[tuple],
    *,
    api_key: str = "",
    model: str = "gpt-4o-mini",
) -> Optional[dict[str, Any]]:
    """
    Ask the LLM to choose chart_type and x/y columns. Returns a dict with
    chart_type, x_col, y_col, title, or None to fall back to heuristics.
    """
    if not api_key or not column_names:
        return None

    system = """You are a charting assistant. Given a user question and the column names of a query result, choose the best chart type and which columns to use for the x-axis and y-axis.

Reply with ONLY a JSON object, no other text. Use this exact shape:
{"chart_type": "bar" | "line" | "scatter" | "histogram", "x": "column_name", "y": "column_name_or_null", "title": "optional short title"}

Rules:
- chart_type must be one of: bar, line, scatter, histogram.
- bar: use for categories vs values (e.g. group by category, show count or average). x = category column, y = value column.
- line: use for trends over an ordered axis (e.g. time). x = ordered dimension, y = value.
- scatter: use for relationship between two numeric variables. x and y = numeric columns.
- histogram: use for distribution of one variable. x = the variable, y can be null.
- "x" and "y" must be exact column names from the list provided. For histogram, set "y" to null.
- Prefer a short "title" that describes the chart (optional).
"""

    user = _build_viz_prompt(question, column_names, rows)
    try:
        from openai import OpenAI
        client = OpenAI(api_key=api_key)
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0,
        )
        content = (response.choices[0].message.content or "").strip()
    except Exception:
        return None

    data = _parse_viz_response(content)
    if not data:
        return None
    return _validate_selection(data, column_names)
