"""News Data Loader for GDELT news volume & sentiment (when available)."""

from __future__ import annotations

import sys
import os
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config.settings import RAW_DATA_DIR

NEWS_COLUMNS = ["date", "resource", "news_volume", "news_sentiment"]


def load_news(resource: str) -> pd.DataFrame:
    """Load news indicators for a single resource."""
    path = RAW_DATA_DIR / f"{resource}_weekly.csv"
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}. Run scripts/generate_data.py first.")
    df = pd.read_csv(path, parse_dates=["date"])
    cols = [c for c in NEWS_COLUMNS if c in df.columns]
    return df[cols]


def load_all_news() -> pd.DataFrame:
    """Load news indicators across all resources."""
    path = RAW_DATA_DIR / "combined_weekly.csv"
    if not path.exists():
        raise FileNotFoundError(f"Combined data not found: {path}. Run scripts/generate_data.py first.")
    df = pd.read_csv(path, parse_dates=["date"])
    cols = [c for c in NEWS_COLUMNS if c in df.columns]
    return df[cols]
