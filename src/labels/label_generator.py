"""
Label Generator
===============
Creates 4-week early-warning binary targets (risk_label = 1 if a
disruption is active or begins within the next LABEL_HORIZON_WEEKS weeks).
"""

from __future__ import annotations

import sys
import os
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config.settings import LABEL_HORIZON_WEEKS, PROCESSED_DATA_DIR
from src.features.pipeline import build_dataset


def generate_labels(df: pd.DataFrame) -> pd.Series:
    """Compute forward 4-week binary disruption target per resource."""
    if "disruption_active" not in df.columns:
        raise ValueError("Column 'disruption_active' is required to generate labels.")

    df_sorted = df.sort_values(["resource", "date"])

    def _look_ahead(group: pd.Series) -> pd.Series:
        rev = group[::-1]
        rolled = rev.rolling(window=LABEL_HORIZON_WEEKS, min_periods=1).max()
        return rolled[::-1]

    labels = (
        df_sorted.groupby("resource")["disruption_active"]
        .transform(_look_ahead)
        .fillna(0)
        .astype(int)
    )
    return labels.reindex(df.index)


def build_labeled_dataset() -> pd.DataFrame:
    """Build feature matrix + forward labels and save labeled_dataset.csv."""
    print("\nBuilding labeled dataset...")
    df = build_dataset()
    df["date"] = pd.to_datetime(df["date"])
    df["risk_label"] = generate_labels(df)

    pos = int(df["risk_label"].sum())
    neg = len(df) - pos
    print(f"  Label distribution: Risk=1 -> {pos} ({100 * pos / len(df):.1f}%), "
          f"Risk=0 -> {neg} ({100 * neg / len(df):.1f}%)")

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED_DATA_DIR / "labeled_dataset.csv"
    df.to_csv(out_path, index=False)
    print(f"  Saved {out_path.name}")
    return df


if __name__ == "__main__":
    build_labeled_dataset()
