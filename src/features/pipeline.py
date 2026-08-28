"""
Feature Engineering Pipeline
=============================
Orchestrates all feature modules and produces a unified weekly
feature matrix ready for model training.
"""

import pandas as pd
import numpy as np

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config.settings import RAW_DATA_DIR, PROCESSED_DATA_DIR

from src.features.price_features import extract_price_features
from src.features.news_features import extract_news_features
from src.features.event_features import extract_event_features
from src.features.additional_features import extract_additional_features


def load_and_merge_raw_data() -> pd.DataFrame:
    """Load the combined weekly CSV from the raw data directory.

    Returns
    -------
    pd.DataFrame
        Raw combined dataset with all resources.
    """
    path = RAW_DATA_DIR / "combined_weekly.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Combined data not found at {path}. "
            "Run `python scripts/generate_data.py` first."
        )
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.sort_values(["resource", "date"]).reset_index(drop=True)
    return df


def run_feature_pipeline(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all feature extraction modules to the raw data.

    Parameters
    ----------
    df : pd.DataFrame
        Raw dataset with columns: date, resource, price, news*, keyword*, etc.

    Returns
    -------
    pd.DataFrame
        Dataset enriched with engineered features, NaN rows from
        rolling windows dropped.
    """
    print("  → Extracting price features...")
    df = extract_price_features(df)

    print("  → Extracting news features...")
    df = extract_news_features(df)

    print("  → Extracting event features...")
    df = extract_event_features(df)

    print("  → Extracting additional features...")
    df = extract_additional_features(df)

    # Drop rows with NaN introduced by rolling windows
    before = len(df)
    df = df.dropna().reset_index(drop=True)
    after = len(df)
    if before != after:
        print(f"  → Dropped {before - after} rows with NaN (from rolling windows)")

    return df


def build_dataset() -> pd.DataFrame:
    """End-to-end pipeline: load raw data → engineer features → save.

    Returns
    -------
    pd.DataFrame
        Feature-engineered dataset saved to data/processed/feature_dataset.csv.
    """
    print("\n📊 Building feature dataset...")
    df = load_and_merge_raw_data()
    print(f"  Raw data loaded: {len(df)} rows")

    df = run_feature_pipeline(df)
    print(f"  Feature dataset: {len(df)} rows, {len(df.columns)} columns")

    # Save
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED_DATA_DIR / "feature_dataset.csv"
    df.to_csv(out_path, index=False)
    print(f"  ✅ Saved to {out_path.name}")

    return df


if __name__ == "__main__":
    build_dataset()
