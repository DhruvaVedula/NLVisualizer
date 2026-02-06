"""SQL safety: allow only SELECT/WITH and block dangerous keywords."""

import re
from typing import Optional

BLOCKED_KEYWORDS = [
    "DROP", "DELETE", "UPDATE", "INSERT", "CREATE", "ALTER",
    "ATTACH", "COPY", "EXPORT", "IMPORT", "PRAGMA",
]


def validate_sql(sql: str) -> tuple[Optional[str], Optional[str]]:
    """
    Validate SQL for safety. Returns (cleaned_sql, None) if valid, else (None, error_message).
    Only allows SELECT or WITH at start (after stripping comments/whitespace).
    """
    stripped = sql.strip()
    if not stripped:
        return None, "Empty query."

    # Normalize for check: uppercase, collapse whitespace
    normalized = " ".join(stripped.upper().split())

    # Must start with SELECT or WITH
    if not (normalized.startswith("SELECT ") or normalized.startswith("WITH ")):
        return None, "Only SELECT and WITH queries are allowed."

    # Block dangerous keywords (as whole words)
    for kw in BLOCKED_KEYWORDS:
        # Word boundary: keyword surrounded by non-alphanumeric
        pattern = r"(?<![a-zA-Z0-9_])" + re.escape(kw) + r"(?![a-zA-Z0-9_])"
        if re.search(pattern, normalized, re.IGNORECASE):
            return None, f"Query contains forbidden keyword: {kw}"

    return stripped, None


def enforce_limit(sql: str, default_limit: int = 200) -> str:
    """If query has no LIMIT, append default LIMIT."""
    normalized = sql.strip().upper()
    if "LIMIT" in normalized:
        return sql
    # Remove trailing semicolon if present, then add LIMIT
    s = sql.rstrip().rstrip(";")
    return f"{s} LIMIT {default_limit}"
