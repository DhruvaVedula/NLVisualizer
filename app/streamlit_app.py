"""
NLQ Heart Viz — Streamlit UI.
Run from project root: streamlit run app/streamlit_app.py
"""

import os
import sys
from pathlib import Path

# Ensure src is on path when running from project root
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import streamlit as st
import pandas as pd

from nlq_heart_viz import data_loader, schema, pipeline, viz

# --- Page config ---
st.set_page_config(page_title="NLQ Heart Viz", layout="wide")
st.title("NLQ Heart Viz")
st.markdown("Ask a natural language question about the Heart Disease dataset.")

# --- Load dataset and schema once ---
@st.cache_data
def load_data_and_schema():
    try:
        df = data_loader.load_heart_dataset()
        sch = schema.build_schema(df)
        schema_text = schema.schema_for_prompt(sch)
        df_normalized = schema.dataframe_with_normalized_columns(df, sch)
        return None, df_normalized, sch, schema_text
    except FileNotFoundError as e:
        return str(e), None, None, None

err_msg, df_heart, schema_obj, schema_text = load_data_and_schema()

# --- Dataset status ---
if err_msg:
    st.error(err_msg)
    st.stop()
# st.success("Dataset loaded from ./kaggle/")

# --- Demo queries (8–12 predefined) ---
DEMO_QUERIES = [
    ("Count by heart disease status", "SELECT heart.heart_disease, COUNT(*) AS cnt FROM heart GROUP BY heart.heart_disease"),
    ("Average age by sex", "SELECT heart.sex, AVG(heart.age) AS avg_age FROM heart GROUP BY heart.sex"),
    ("Cholesterol distribution (sample)", "SELECT heart.cholesterol FROM heart"),
    ("Max HR by chest pain type", "SELECT heart.chest_pain_type, AVG(heart.max_hr) AS avg_max_hr FROM heart GROUP BY heart.chest_pain_type"),
    ("Age vs cholesterol (scatter)", "SELECT heart.age, heart.cholesterol FROM heart"),
    ("Count by exercise angina", "SELECT heart.exercise_angina, COUNT(*) AS cnt FROM heart GROUP BY heart.exercise_angina"),
    ("Average BP by heart disease", "SELECT heart.heart_disease, AVG(heart.bp) AS avg_bp FROM heart GROUP BY heart.heart_disease"),
    ("ST depression distribution", "SELECT heart.st_depression FROM heart"),
    ("Number of vessels by thallium", "SELECT heart.thallium, COUNT(*) AS cnt FROM heart GROUP BY heart.thallium"),
    ("FBS over 120 count", "SELECT heart.fbs_over_120, COUNT(*) AS cnt FROM heart GROUP BY heart.fbs_over_120"),
]

# --- Main: question input ---
if "question" not in st.session_state:
    st.session_state.question = ""
example = st.selectbox("Example prompts", ["— Select an example —"] + [q[0] for q in DEMO_QUERIES], index=0, key="ex")
if example != "— Select an example —":
    st.session_state.question = example
question = st.text_input("Your question", value=st.session_state.question, key="question", placeholder="e.g. Show average cholesterol by heart disease status")
run_click = st.button("Run")

# --- Chart type override ---
chart_type = st.selectbox("Chart type", ["auto", "bar", "line", "scatter", "histogram"], index=0)

# --- Run pipeline ---
if run_click:
    if not question.strip():
        st.warning("Please enter a question.")
    else:
        api_key = os.environ.get("OPENAI_API_KEY", "")
        if not api_key:
            st.warning("Set OPENAI_API_KEY in your .env file to use the LLM.")
        out = pipeline.run(
            question.strip(),
            df_heart,
            schema_text,
            api_key=api_key,
            chart_type=chart_type,
        )
        if out["error"]:
            st.error(out["error"])
        st.subheader("Generated SQL")
        st.code(out["sql"] or "(none)", language="sql")
        if out["rows"]:
            st.subheader("Results (first 200 rows)")
            display_cols = out["column_names"]
            st.dataframe(pd.DataFrame(out["rows"], columns=display_cols), use_container_width=True)
            if out["figure"]:
                st.plotly_chart(out["figure"], use_container_width=True)
            if out.get("labels"):
                st.caption(f"Labels: {out['labels']}")
        if out.get("execution_time_sec") is not None:
            st.caption(f"Execution time: {out['execution_time_sec']} s")
