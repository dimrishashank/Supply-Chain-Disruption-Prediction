"""Price Data Loader for weekly commodity market series."""

from __future__ import annotations

import sys
import os
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config.settings import RAW_DATA_DIR


def load_prices(resource: str) -> pd.DataFrame:
    """Load weekly price & volume series for a single resource."""
    path = RAW_DATA_DIR / f"{resource}_weekly.csv"
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}. Run scripts/generate_data.py first.")
    df = pd.read_csv(path, parse_dates=["date"])
    cols = [c for c in ["date", "resource", "price", "volume", "vix_close"] if c in df.columns]
    return df[cols]


def load_all_prices() -> pd.DataFrame:
    """Load weekly price & volume series across all resources."""
    path = RAW_DATA_DIR / "combined_weekly.csv"
    if not path.exists():
        raise FileNotFoundError(f"Combined data not found: {path}. Run scripts/generate_data.py first.")
    df = pd.read_csv(path, parse_dates=["date"])
    cols = [c for c in ["date", "resource", "price", "volume", "vix_close"] if c in df.columns]
    return df[cols]
