"""DuckDB execution over the heart DataFrame."""

from typing import Any

import duckdb
import pandas as pd

from .config import DEFAULT_LIMIT
from .safety import validate_sql, enforce_limit


def run_query(conn: duckdb.DuckDBPyConnection, sql: str) -> tuple[list[tuple], list[str]]:
    """
    Run SQL against the DuckDB connection (table 'heart' must already be registered).
    Returns (rows, column_names).
    """
    validated, error = validate_sql(sql)
    if error:
        raise ValueError(error)
    sql = enforce_limit(validated, default_limit=DEFAULT_LIMIT)
    result = conn.execute(sql)
    rows = result.fetchall()
    col_names = [d[0] for d in result.description]
    return rows, col_names


def create_connection(df: pd.DataFrame) -> duckdb.DuckDBPyConnection:
    """Register DataFrame as table 'heart' and return DuckDB connection."""
    conn = duckdb.connect(":memory:")
    conn.register("heart", df)
    return conn
