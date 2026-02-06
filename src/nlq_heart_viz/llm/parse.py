"""Parse LLM output: SQL and JSON labels from triple-quote format."""

import json
import re
from typing import Optional

SQL_START = "'''SQL"
SQL_END = "'''"
JSON_START = "'''json"
JSON_END = "'''"


def extract_sql(content: str) -> Optional[str]:
    """
    Extract SQL from content between '''SQL and '''.
    Returns None if not found or empty.
    """
    start = content.find(SQL_START)
    if start == -1:
        return None
    start += len(SQL_START)
    end = content.find(SQL_END, start)
    if end == -1:
        return None
    trimmed = content[start:end].strip()
    return trimmed if trimmed else None


def extract_labels(content: str) -> list[str]:
    """
    Extract JSON list of labels from content between '''json and '''.
    Returns empty list if not found or invalid JSON.
    """
    start = content.find(JSON_START)
    if start == -1:
        return []
    start += len(JSON_START)
    end = content.find(JSON_END, start)
    if end == -1:
        return []
    raw = content[start:end].strip()
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return [str(x) for x in parsed]
        return []
    except json.JSONDecodeError:
        return []
