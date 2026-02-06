# NLQ Heart Viz

A locally hosted portfolio tool that turns **natural language questions** about the Heart Disease dataset into **SQL** and **Plotly visualizations**.

- Ask a question in plain English.
- An LLM generates SQL (OpenAI).
- SQL runs in **DuckDB** over the dataset (no external DB).
- Results are shown as a table and an auto-selected **Plotly** chart.

## Quick start

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

Place your Heart Disease CSV under `./kaggle/` (e.g. `kaggle/heartdisease/Heart_Disease_Prediction.csv`). The app will auto-detect it and infer the schema.

## Configuration

- **API key**: Set `OPENAI_API_KEY` in a `.env` file in the project root.

## Project structure

```
├── app/streamlit_app.py    # Streamlit UI
├── src/nlq_heart_viz/      # Core library
│   ├── config.py
│   ├── data_loader.py      # Load CSV from ./kaggle/
│   ├── schema.py           # Auto schema from DataFrame
│   ├── db.py               # DuckDB execution
│   ├── safety.py           # SQL validation & LIMIT
│   ├── viz.py              # Plotly auto-chart
│   ├── pipeline.py         # NL → SQL → run → viz
│   └── llm/                # Client, prompts, parsing
├── kaggle/                 # Put Heart Disease CSV here
├── sqlbot.txt              # Reference (do not modify)
├── requirements.txt
└── .env.example
```

## License

MIT (see LICENSE).
