"""
Price Data Loader
=================
Utilities for loading commodity price data from generated CSV files.
"""

import pandas as pd
from pathlib import Path

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config.settings import RAW_DATA_DIR, RESOURCES


def load_prices(resource: str) -> pd.DataFrame:
    """Load price data for a single resource.

    Parameters
    ----------
    resource : str
        Resource name (e.g., 'DRAM', 'Neon', 'Copper', 'Lithium').

    Returns
    -------
    pd.DataFrame
        DataFrame with columns: date, resource, price.
    """
    path = RAW_DATA_DIR / f"{resource}_weekly.csv"
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}. Run generate_data.py first.")
    df = pd.read_csv(path, parse_dates=["date"])
    return df[["date", "resource", "price"]]


def load_all_prices() -> pd.DataFrame:
    """Load price data for all resources from the combined dataset.

    Returns
    -------
    pd.DataFrame
        Combined price data for all resources.
    """
    path = RAW_DATA_DIR / "combined_weekly.csv"
    if not path.exists():
        raise FileNotFoundError(f"Combined data not found: {path}. Run generate_data.py first.")
    df = pd.read_csv(path, parse_dates=["date"])
    return df[["date", "resource", "price"]]
