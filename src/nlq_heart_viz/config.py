"""Configuration and environment loading."""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Paths relative to project root (where streamlit is run from)
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
KAGGLE_DIR = PROJECT_ROOT / "kaggle"

# API key read via os.environ in app and llm client
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

# SQL safety
DEFAULT_LIMIT = 200
