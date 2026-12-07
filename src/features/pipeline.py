"""
Feature Engineering Pipeline
============================
Orchestrates causal market, VIX, trade-intervention, and historical
feature extraction from raw weekly commodity records.
"""

from __future__ import annotations

import sys
import os
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config.settings import RAW_DATA_DIR, PROCESSED_DATA_DIR
from src.features.price_features import extract_price_features
from src.features.news_features import extract_news_features
from src.features.event_features import extract_event_features
from src.features.additional_features import extract_additional_features


def load_and_merge_raw_data() -> pd.DataFrame:
    """Load consolidated weekly raw dataset."""
    path = RAW_DATA_DIR / "combined_weekly.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Combined data not found at {path}. Run `python scripts/generate_data.py` first."
        )
    df = pd.read_csv(path, parse_dates=["date"])
    return df.sort_values(["resource", "date"]).reset_index(drop=True)


def run_feature_pipeline(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all feature modules and drop initial rolling-window NaNs."""
    df = extract_price_features(df)
    df = extract_news_features(df)
    df = extract_event_features(df)
    df = extract_additional_features(df)

    before = len(df)
    df = df.dropna().reset_index(drop=True)
    after = len(df)
    if before != after:
        print(f"  Dropped {before - after} warm-up rows with rolling NaNs")
    return df


def build_dataset() -> pd.DataFrame:
    """Build and export feature_dataset.csv."""
    print("\nBuilding feature dataset...")
    df = load_and_merge_raw_data()
    print(f"  Raw data loaded: {len(df)} rows")
    df = run_feature_pipeline(df)
    print(f"  Feature dataset: {len(df)} rows, {len(df.columns)} columns")

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED_DATA_DIR / "feature_dataset.csv"
    df.to_csv(out_path, index=False)
    print(f"  Saved {out_path.name}")
    return df


if __name__ == "__main__":
    build_dataset()
