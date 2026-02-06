"""Load Heart Disease dataset from ./kaggle/ folder."""

from pathlib import Path
from typing import Optional

import pandas as pd

from .config import KAGGLE_DIR

# Preferred filenames (in order)
PREFERRED_NAMES = ["Heart_Disease_Prediction.csv", "heart.csv"]


def find_csv_in_kaggle() -> Optional[Path]:
    """
    Search inside ./kaggle/ for a dataset CSV.
    Prefer Heart_Disease_Prediction.csv or heart.csv; if multiple CSVs exist, pick largest row count.
    """
    if not KAGGLE_DIR.exists():
        return None

    candidates: list[tuple[Path, int]] = []

    for path in KAGGLE_DIR.rglob("*.csv"):
        try:
            # Count rows without loading full file (approximate: count newlines)
            with open(path, "rb") as f:
                n = sum(1 for _ in f) - 1  # subtract header
            if n >= 0:
                candidates.append((path, n))
        except (OSError, IOError):
            continue

    if not candidates:
        return None

    # Prefer by filename first
    for name in PREFERRED_NAMES:
        for path, n in candidates:
            if path.name == name:
                return path

    # Otherwise pick largest row count
    candidates.sort(key=lambda x: x[1], reverse=True)
    return candidates[0][0]


def load_heart_dataset() -> pd.DataFrame:
    """
    Load the Heart Disease CSV from ./kaggle/ into a pandas DataFrame.
    Raises FileNotFoundError with message suitable for Streamlit if not found.
    """
    path = find_csv_in_kaggle()
    if path is None:
        raise FileNotFoundError("Dataset not found in ./kaggle/")
    return pd.read_csv(path)
