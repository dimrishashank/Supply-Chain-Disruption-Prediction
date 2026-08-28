"""
Historical Data Loader
======================
Utilities for loading historical shortage data and the disruption catalog.
"""

import json
import pandas as pd

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config.settings import RAW_DATA_DIR, EVENTS_DATA_DIR, DISRUPTION_EVENTS

HIST_COLUMNS = [
    "date", "resource",
    "country_concentration", "past_shortages_count",
    "avg_severity", "time_since_last_disruption",
]


def load_historical(resource: str) -> pd.DataFrame:
    """Load historical shortage features for a single resource."""
    path = RAW_DATA_DIR / f"{resource}_weekly.csv"
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}. Run generate_data.py first.")
    df = pd.read_csv(path, parse_dates=["date"])
    cols = [c for c in HIST_COLUMNS if c in df.columns]
    return df[cols]


def get_disruption_catalog() -> list[dict]:
    """Load the disruption events catalog.

    Tries the JSON file first, falls back to config constant.
    """
    catalog_path = EVENTS_DATA_DIR / "disruption_catalog.json"
    if catalog_path.exists():
        with open(catalog_path, "r") as f:
            return json.load(f)
    return DISRUPTION_EVENTS
