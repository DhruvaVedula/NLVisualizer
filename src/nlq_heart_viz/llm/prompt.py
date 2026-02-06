"""Build system and user prompts for LLM SQL generation."""


def build_system_prompt(schema_text: str) -> str:
    """System prompt with schema and rules (use normalized columns, heart.column, etc.)."""
    return f"""You are an AI assistant that generates SQL for the Heart Disease dataset.

{schema_text}

Rules:
- Use only the columns listed above. Do not hallucinate columns.
- Always qualify columns with the table name: heart.column_name
- Only output SELECT or WITH queries. No CREATE TABLE, no DROP, etc.
- Prefer simple SQL. Avoid ROUND. Include a LIMIT (e.g. LIMIT 200).
- Output format:
  1) SQL between triple single quotes with prefix SQL: '''SQL
SELECT ...
'''
  2) JSON list of display labels between triple single quotes with prefix json: '''json
["label1", "label2"]
'''
- Label rules: prefix with mOnEy- for money, pErCeNt- for percent; otherwise plain labels.

Examples:

Group by category:
Question: "How many patients by heart disease status?"
'''SQL
SELECT heart.heart_disease, COUNT(*) AS cnt
FROM heart
GROUP BY heart.heart_disease
LIMIT 200
'''
'''json
["Heart Disease", "Count"]
'''

Correlation (two numerics):
Question: "Age vs cholesterol"
'''SQL
SELECT heart.age, heart.cholesterol
FROM heart
LIMIT 200
'''
'''json
["Age", "Cholesterol"]
'''

Distribution (one column):
Question: "Distribution of max heart rate"
'''SQL
SELECT heart.max_hr
FROM heart
LIMIT 200
'''
'''json
["Max HR"]
'''
"""


def build_fix_prompt(question: str, sql: str, error_message: str) -> str:
    """User prompt for retry: fix the SQL that failed."""
    return f"""The following SQL failed with error. Please fix it and return valid SQL and labels in the same format ('''SQL ... ''' and '''json [...] ''').

Question: {question}

SQL that failed:
{sql}

DuckDB error: {error_message}
"""
