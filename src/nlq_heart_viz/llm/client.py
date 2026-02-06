"""LLM client for OpenAI."""

from typing import Optional

from openai import OpenAI

from .parse import extract_sql, extract_labels
from .prompt import build_system_prompt, build_fix_prompt


def get_sql_and_labels(
    question: str,
    schema_text: str,
    *,
    api_key: str = "",
    model: str = "gpt-4o-mini",
) -> tuple[Optional[str], list[str], str]:
    """
    Call OpenAI to get SQL and labels for the question.
    Returns (sql, labels, raw_content). sql/labels may be None/empty on parse failure.
    """
    if not api_key:
        return None, [], "API key not set. Set OPENAI_API_KEY in .env."

    try:
        client = OpenAI(api_key=api_key)
    except Exception as e:
        return None, [], str(e)

    system_prompt = build_system_prompt(schema_text)
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": question},
            ],
            temperature=0,
        )
        content = (response.choices[0].message.content or "").strip()
    except Exception as e:
        return None, [], str(e)

    sql = extract_sql(content)
    labels = extract_labels(content)
    return sql, labels, content


def get_sql_and_labels_retry(
    question: str,
    schema_text: str,
    previous_sql: str,
    error_message: str,
    *,
    api_key: str = "",
    model: str = "gpt-4o-mini",
) -> tuple[Optional[str], list[str], str]:
    """
    On DuckDB execution error, ask the LLM to fix the SQL and return the corrected
    SQL and labels. Used for one automatic retry (per PRD FR6).
    """
    if not api_key:
        return None, [], "API key not set."

    try:
        client = OpenAI(api_key=api_key)
    except Exception as e:
        return None, [], str(e)

    system_prompt = build_system_prompt(schema_text)
    user_message = build_fix_prompt(question, previous_sql, error_message)
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            temperature=0,
        )
        content = (response.choices[0].message.content or "").strip()
    except Exception as e:
        return None, [], str(e)

    sql = extract_sql(content)
    labels = extract_labels(content)
    return sql, labels, content
