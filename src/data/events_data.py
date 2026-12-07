"""Events Data Loader for weekly trade restriction and policy-shock flags."""

from __future__ import annotations

import sys
import os
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config.settings import RAW_DATA_DIR

EVENT_COLUMNS = [
    "date",
    "resource",
    "trade_restriction_active",
    "export_restriction_active",
    "policy_shock_active",
    "disruption_active",
]


def load_events(resource: str) -> pd.DataFrame:
    """Load weekly intervention & disruption flags for a single resource."""
    path = RAW_DATA_DIR / f"{resource}_weekly.csv"
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}. Run scripts/generate_data.py first.")
    df = pd.read_csv(path, parse_dates=["date"])
    cols = [c for c in EVENT_COLUMNS if c in df.columns]
    return df[cols]


def load_all_events() -> pd.DataFrame:
    """Load weekly intervention & disruption flags across all resources."""
    path = RAW_DATA_DIR / "combined_weekly.csv"
    if not path.exists():
        raise FileNotFoundError(f"Combined data not found: {path}. Run scripts/generate_data.py first.")
    df = pd.read_csv(path, parse_dates=["date"])
    cols = [c for c in EVENT_COLUMNS if c in df.columns]
    return df[cols]
