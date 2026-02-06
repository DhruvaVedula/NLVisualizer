"""End-to-end pipeline: question → SQL → DuckDB → visualization."""

import time
from typing import Any, Optional

import pandas as pd

from . import db
from . import safety
from . import viz
from . import viz_selector
from .llm import get_sql_and_labels, get_sql_and_labels_retry


def run(
    question: str,
    df: pd.DataFrame,
    schema_text: str,
    *,
    api_key: str = "",
    model: str = "gpt-4o-mini",
    chart_type: viz.ChartType = "auto",
) -> dict[str, Any]:
    """
    Run full pipeline: LLM → SQL → validate → execute → chart.
    On DuckDB execution error, retry once by asking the LLM to fix the SQL (FR6).
    Returns dict with: sql, labels, rows, column_names, figure, error, execution_time_sec.
    """
    result: dict[str, Any] = {
        "sql": None,
        "labels": [],
        "rows": [],
        "column_names": [],
        "figure": None,
        "error": None,
        "execution_time_sec": None,
    }
    start = time.perf_counter()

    # 1) Get SQL and labels from LLM
    sql, labels, raw = get_sql_and_labels(
        question,
        schema_text,
        api_key=api_key,
        model=model,
    )
    if not sql:
        result["error"] = raw or "No SQL generated."
        result["execution_time_sec"] = round(time.perf_counter() - start, 2)
        return result

    result["sql"] = sql
    result["labels"] = labels

    # 2) Execute (db.run_query validates and enforces LIMIT; one retry on DuckDB error)
    conn = db.create_connection(df)
    try:
        rows, column_names = db.run_query(conn, sql)
    except ValueError as e:
        result["error"] = str(e)
        result["execution_time_sec"] = round(time.perf_counter() - start, 2)
        return result
    except Exception as e:
        error_msg = str(e)
        # Retry: ask LLM to fix
        sql2, labels2, _ = get_sql_and_labels_retry(
            question,
            schema_text,
            result["sql"],
            error_msg,
            api_key=api_key,
            model=model,
        )
        if sql2:
            try:
                rows, column_names = db.run_query(conn, sql2)
                result["sql"] = sql2
                result["labels"] = labels2 if labels2 else result["labels"]
            except Exception as e2:
                result["error"] = f"Retry failed: {e2}"
                result["execution_time_sec"] = round(time.perf_counter() - start, 2)
                return result
        else:
            result["error"] = f"Execution failed: {error_msg}. Could not fix."
            result["execution_time_sec"] = round(time.perf_counter() - start, 2)
            return result
    finally:
        conn.close()

    result["rows"] = rows
    result["column_names"] = column_names

    # 4) Display labels: use cleaned if we have them, else column_names
    display_labels = viz.clean_labels_for_display(result["labels"]) if result["labels"] else column_names
    if len(display_labels) != len(column_names):
        display_labels = column_names

    # 5) Build chart: when auto, ask AI for chart type and x/y; else use heuristics
    if chart_type == "auto" and api_key:
        selection = viz_selector.select_chart(
            question,
            display_labels,
            rows,
            api_key=api_key,
            model=model,
        )
        if selection:
            result["figure"] = viz.build_chart(
                rows,
                display_labels,
                chart_type=selection["chart_type"],
                title=selection.get("title"),
                x_col=selection.get("x_col"),
                y_col=selection.get("y_col"),
            )
        else:
            result["figure"] = viz.build_chart(rows, display_labels, chart_type="auto")
    else:
        result["figure"] = viz.build_chart(rows, display_labels, chart_type=chart_type)
    result["execution_time_sec"] = round(time.perf_counter() - start, 2)
    return result


def run_demo_query(
    sql: str,
    df: pd.DataFrame,
    chart_type: viz.ChartType = "auto",
) -> dict[str, Any]:
    """
    Run a predefined SQL query (demo mode). No LLM. Still validate and visualize.
    """
    result: dict[str, Any] = {
        "sql": sql,
        "labels": [],
        "rows": [],
        "column_names": [],
        "figure": None,
        "error": None,
        "execution_time_sec": None,
    }
    start = time.perf_counter()

    validated, err = safety.validate_sql(sql)
    if err:
        result["error"] = err
        result["execution_time_sec"] = round(time.perf_counter() - start, 2)
        return result
    sql = safety.enforce_limit(validated)

    conn = db.create_connection(df)
    try:
        rows, column_names = db.run_query(conn, sql)
    except Exception as e:
        result["error"] = str(e)
        result["execution_time_sec"] = round(time.perf_counter() - start, 2)
        return result
    finally:
        conn.close()

    result["rows"] = rows
    result["column_names"] = column_names
    result["labels"] = column_names
    result["figure"] = viz.build_chart(rows, column_names, chart_type=chart_type)
    result["execution_time_sec"] = round(time.perf_counter() - start, 2)
    return result
