"""
Label Generator
===============
Creates binary risk labels for supervised learning.

Label definition
----------------
Risk = 1 : A documented supply disruption **begins** within the next
           LABEL_HORIZON_WEEKS weeks for this resource.
Risk = 0 : No disruption in the forecast horizon.
"""

import pandas as pd
import numpy as np

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config.settings import (
    DISRUPTION_EVENTS, LABEL_HORIZON_WEEKS, PROCESSED_DATA_DIR,
)
from src.features.pipeline import build_dataset


def generate_labels(df: pd.DataFrame) -> pd.Series:
    """Generate binary risk labels for each row using dataset ground truth.
    
    Risk = 1 if a documented disruption is active or starts within the next
    ``LABEL_HORIZON_WEEKS`` weeks.
    """
    labels = pd.Series(0, index=df.index, dtype=int)
    
    if "disruption_active" not in df.columns:
        print("WARNING: disruption_active not found in dataframe! Returning all 0 labels.")
        return labels
        
    # We group by resource and do a rolling window look-ahead
    # Since dates are sorted ascending, we can reverse, do rolling max, and reverse back
    # or just use shift and sum.
    
    def look_ahead(group):
        # Reverse the series so we look into the future
        rev = group[::-1]
        # Rolling max over horizon
        rolled = rev.rolling(window=LABEL_HORIZON_WEEKS, min_periods=1).max()
        # Reverse back
        return rolled[::-1]
        
    labels = df.groupby('resource')['disruption_active'].transform(look_ahead).fillna(0).astype(int)
    
    return labels


def build_labeled_dataset() -> pd.DataFrame:
    """Build the full labeled dataset: features + binary risk labels.

    Returns
    -------
    pd.DataFrame
        Labeled dataset saved to data/processed/labeled_dataset.csv.
    """
    print("\n🏷️  Building labeled dataset...")
    df = build_dataset()

    # Ensure date column is datetime
    df["date"] = pd.to_datetime(df["date"])

    labels = generate_labels(df)
    df["risk_label"] = labels

    pos = int(labels.sum())
    neg = len(labels) - pos
    print(f"  Label distribution: Risk=1 → {pos} ({100*pos/len(labels):.1f}%),  "
          f"Risk=0 → {neg} ({100*neg/len(labels):.1f}%)")

    # Save
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED_DATA_DIR / "labeled_dataset.csv"
    df.to_csv(out_path, index=False)
    print(f"  ✅ Saved to {out_path.name}")

    return df


if __name__ == "__main__":
    build_labeled_dataset()
