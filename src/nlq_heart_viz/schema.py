"""Auto-generate schema from DataFrame for prompt engineering."""

import re
from typing import Any, Literal

import pandas as pd

ColumnType = Literal["numeric", "categorical", "boolean_like"]

TABLE_NAME = "heart"


def _normalize_column_name(raw: str) -> str:
    """Normalize to SQL-safe: lowercase, spaces→underscores, remove parens and non-alphanumeric."""
    s = raw.strip().lower()
    s = re.sub(r"\s+", "_", s)
    s = re.sub(r"[()]", "", s)
    s = re.sub(r"[^a-z0-9_]", "", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s or "column"


def _infer_column_type(series: pd.Series) -> ColumnType:
    """Infer type: numeric, categorical, or boolean_like."""
    if series.dtype in ("int64", "float64", "int32", "float32"):
        # Check for boolean-like (0/1 or few distinct)
        n = series.nunique()
        if n <= 2 and set(series.dropna().astype(int).unique()) <= {0, 1}:
            return "boolean_like"
        return "numeric"

    if series.dtype == "object" or series.dtype.name == "category":
        return "categorical"

    # Try numeric
    try:
        pd.to_numeric(series)
        return "numeric"
    except (ValueError, TypeError):
        pass

    return "categorical"


def build_schema(df: pd.DataFrame) -> dict[str, Any]:
    """
    Build schema from DataFrame. Returns dict with:
    - table_name
    - columns: list of {name, original_name, type}
    - original_to_normalized: dict
    - normalized_to_original: dict
    """
    columns: list[dict[str, Any]] = []
    original_to_normalized: dict[str, str] = {}
    normalized_to_original: dict[str, str] = {}

    for raw_name in df.columns:
        norm = _normalize_column_name(str(raw_name))
        # Avoid duplicate normalized names
        base = norm
        i = 0
        while norm in normalized_to_original:
            i += 1
            norm = f"{base}_{i}"
        col_type = _infer_column_type(df[raw_name])
        columns.append({
            "name": norm,
            "original_name": str(raw_name),
            "type": col_type,
        })
        original_to_normalized[str(raw_name)] = norm
        normalized_to_original[norm] = str(raw_name)

    return {
        "table_name": TABLE_NAME,
        "columns": columns,
        "original_to_normalized": original_to_normalized,
        "normalized_to_original": normalized_to_original,
    }


def schema_for_prompt(schema: dict[str, Any]) -> str:
    """Format schema as text for LLM system prompt."""
    lines = [f"Table: {schema['table_name']}", "Columns:"]
    for c in schema["columns"]:
        lines.append(f"  - {c['name']} ({c['type']}): from CSV column \"{c['original_name']}\"")
    return "\n".join(lines)


def dataframe_with_normalized_columns(df: pd.DataFrame, schema: dict[str, Any]) -> pd.DataFrame:
    """Return a copy of df with column names normalized for SQL (heart.column_name)."""
    mapping = schema.get("original_to_normalized", {})
    return df.rename(columns=mapping)
