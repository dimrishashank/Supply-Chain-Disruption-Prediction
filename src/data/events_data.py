"""
Events Data Loader
==================
Utilities for loading binary event indicator data.
"""

import pandas as pd

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config.settings import RAW_DATA_DIR

EVENT_COLUMNS = [
    "date", "resource",
    "export_ban", "war_conflict", "sanction", "trade_restriction",
]


def load_events(resource: str) -> pd.DataFrame:
    """Load event indicators for a single resource."""
    path = RAW_DATA_DIR / f"{resource}_weekly.csv"
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}. Run generate_data.py first.")
    df = pd.read_csv(path, parse_dates=["date"])
    cols = [c for c in EVENT_COLUMNS if c in df.columns]
    return df[cols]


def load_all_events() -> pd.DataFrame:
    """Load event indicators for all resources."""
    path = RAW_DATA_DIR / "combined_weekly.csv"
    if not path.exists():
        raise FileNotFoundError(f"Combined data not found: {path}. Run generate_data.py first.")
    df = pd.read_csv(path, parse_dates=["date"])
    cols = [c for c in EVENT_COLUMNS if c in df.columns]
    return df[cols]
