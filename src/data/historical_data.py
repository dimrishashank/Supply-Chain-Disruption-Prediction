"""Historical Data & Catalog Loader."""

from __future__ import annotations

import json
import sys
import os
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config.settings import RAW_DATA_DIR, EVENTS_DATA_DIR, DISRUPTION_EVENTS

HIST_COLUMNS = ["date", "resource", "disruption_active", "event_severity"]


def load_historical(resource: str) -> pd.DataFrame:
    """Load historical disruption series for a single resource."""
    path = RAW_DATA_DIR / f"{resource}_weekly.csv"
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}. Run scripts/generate_data.py first.")
    df = pd.read_csv(path, parse_dates=["date"])
    cols = [c for c in HIST_COLUMNS if c in df.columns]
    return df[cols]


def get_disruption_catalog() -> list[dict]:
    """Load curated historical disruption catalog."""
    catalog_path = EVENTS_DATA_DIR / "disruption_catalog.json"
    if catalog_path.exists():
        with open(catalog_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return DISRUPTION_EVENTS
