"""Auto visualization with Plotly from SQL result data."""

from typing import Literal, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

ChartType = Literal["auto", "bar", "line", "scatter", "histogram"]


def _is_numeric(series: pd.Series) -> bool:
    try:
        pd.to_numeric(series)
        return True
    except (ValueError, TypeError):
        return False


def _is_likely_categorical(series: pd.Series, max_unique: int = 15) -> bool:
    """Treat low-cardinality numeric (e.g. sex 0/1) as categorical for bar charts."""
    if series.dtype == object or str(series.dtype) == "category":
        return True
    try:
        pd.to_numeric(series)
        return series.nunique() <= max_unique
    except (ValueError, TypeError):
        return True


def _is_date_like(series: pd.Series) -> bool:
    if series.dtype == "datetime64[ns]":
        return True
    try:
        pd.to_datetime(series, errors="coerce")
        return pd.to_datetime(series, errors="coerce").notna().all()
    except Exception:
        return False


def _infer_chart_type(df: pd.DataFrame) -> ChartType:
    """
    Heuristics: 1 cat-like + 1 value-like num → bar; date-like + num → line;
    2+ value-like nums → scatter; 1 num or 1 cat only → histogram.
    """
    numeric = [c for c in df.columns if _is_numeric(df[c])]
    # For bar chart, treat low-cardinality numeric (e.g. sex 0/1) as category
    category_like = [c for c in df.columns if _is_likely_categorical(df[c])]
    value_numeric = [c for c in numeric if not _is_likely_categorical(df[c])]
    date_like = [c for c in df.columns if _is_date_like(df[c])]

    if len(category_like) >= 1 and (len(value_numeric) >= 1 or len(numeric) >= 1):
        return "bar"
    if len(date_like) >= 1 and len(numeric) >= 1:
        return "line"
    if len(value_numeric) >= 2 or (len(numeric) >= 2 and len(category_like) == 0):
        return "scatter"
    if len(numeric) == 1 or len(category_like) >= 1:
        return "histogram"
    return "histogram"


def _get_xy_columns(df: pd.DataFrame, chart_type: ChartType) -> tuple[Optional[str], Optional[str]]:
    """Pick x and y column names for the chosen chart type."""
    numeric = [c for c in df.columns if _is_numeric(df[c])]
    category_like = [c for c in df.columns if _is_likely_categorical(df[c])]
    value_numeric = [c for c in numeric if not _is_likely_categorical(df[c])]
    date_like = [c for c in df.columns if _is_date_like(df[c])]

    if chart_type == "bar":
        # X = categories (group), Y = values (height). Never use same column for both.
        if len(df.columns) >= 2 and _is_numeric(df[df.columns[1]]):
            # Two columns: first is group (x), second is value (y) - e.g. sex vs avg_age
            return df.columns[0], df.columns[1]
        if category_like and value_numeric:
            return category_like[0], value_numeric[0]
        if len(numeric) >= 2:
            return numeric[0], numeric[1]
        if numeric or category_like:
            c = numeric[0] if numeric else category_like[0]
            return c, None
        return list(df.columns)[0], list(df.columns)[1] if len(df.columns) > 1 else None
    if chart_type == "line":
        x = date_like[0] if date_like else (category_like[0] if category_like else list(df.columns)[0])
        y = numeric[0] if numeric else (list(df.columns)[1] if len(df.columns) > 1 else None)
        return x, y
    if chart_type == "scatter":
        x = numeric[0] if len(numeric) >= 1 else list(df.columns)[0]
        y = numeric[1] if len(numeric) >= 2 else (list(df.columns)[1] if len(df.columns) > 1 else None)
        return x, y
    if chart_type == "histogram":
        x = category_like[0] if category_like else (numeric[0] if numeric else list(df.columns)[0])
        return x, None
    return list(df.columns)[0], list(df.columns)[1] if len(df.columns) > 1 else None


def build_chart(
    rows: list[tuple],
    column_names: list[str],
    *,
    chart_type: ChartType = "auto",
    title: Optional[str] = None,
    x_col: Optional[str] = None,
    y_col: Optional[str] = None,
) -> go.Figure:
    """
    Build a Plotly figure from query result (rows + column_names).
    chart_type: auto | bar | line | scatter | histogram.
    When x_col/y_col are provided (e.g. from AI viz selector), use them; otherwise infer.
    """
    if not rows or not column_names:
        return go.Figure().add_annotation(text="No data to visualize", showarrow=False)

    df = pd.DataFrame(rows, columns=column_names)
    col_set = set(column_names)

    if chart_type == "auto":
        chart_type = _infer_chart_type(df)

    if x_col is not None and x_col in col_set:
        x_use, y_use = x_col, y_col if (y_col and y_col in col_set) else None
    else:
        x_use, y_use = _get_xy_columns(df, chart_type)
    title = title or f"{chart_type.title()} chart"

    fig: go.Figure
    if chart_type == "bar":
        if y_use:
            fig = px.bar(df, x=x_use, y=y_use, title=title)
        else:
            fig = px.histogram(df, x=x_use, title=title)
    elif chart_type == "line":
        fig = px.line(df, x=x_use, y=y_use, title=title) if y_use else px.line(df, x=x_use, title=title)
    elif chart_type == "scatter":
        fig = px.scatter(df, x=x_use, y=y_use, title=title) if y_use else px.scatter(df, x=x_use, title=title)
    else:  # histogram
        fig = px.histogram(df, x=x_use, title=title)
    return fig


def clean_labels_for_display(labels: list[str]) -> list[str]:
    """Convert mOnEy- / pErCeNt- prefixes to display form ($ / %)."""
    out = []
    for s in labels:
        t = str(s).strip()
        if t.startswith("mOnEy-"):
            out.append(t[6:].strip() + " ($)")
        elif t.startswith("pErCeNt-"):
            out.append(t[8:].strip() + " (%)")
        else:
            out.append(t)
    return out
