"""
News Data Loader
================
Utilities for loading news / sentiment data from generated CSV files.
"""

import pandas as pd

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config.settings import RAW_DATA_DIR

NEWS_COLUMNS = [
    "date", "resource",
    "positive_news", "negative_news", "neutral_news",
    "keyword_strike", "keyword_sanction", "keyword_shortage",
    "keyword_factory_fire", "keyword_earthquake", "keyword_AI_demand",
    "keyword_export_ban", "keyword_war",
]


def load_news(resource: str) -> pd.DataFrame:
    """Load news data for a single resource."""
    path = RAW_DATA_DIR / f"{resource}_weekly.csv"
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}. Run generate_data.py first.")
    df = pd.read_csv(path, parse_dates=["date"])
    cols = [c for c in NEWS_COLUMNS if c in df.columns]
    return df[cols]


def load_all_news() -> pd.DataFrame:
    """Load news data for all resources."""
    path = RAW_DATA_DIR / "combined_weekly.csv"
    if not path.exists():
        raise FileNotFoundError(f"Combined data not found: {path}. Run generate_data.py first.")
    df = pd.read_csv(path, parse_dates=["date"])
    cols = [c for c in NEWS_COLUMNS if c in df.columns]
    return df[cols]
