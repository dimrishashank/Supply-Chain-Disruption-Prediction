"""
Dataset Consolidation
=====================
Merges real market data, VIX macro fear index, GTA trade alerts,
and curated historical ground truth into unified weekly CSVs.
"""

from __future__ import annotations

import sys
import os
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config.settings import RAW_DATA_DIR, RESOURCES


def consolidate() -> pd.DataFrame:
    """Consolidate real raw feeds into combined_weekly.csv and per-resource CSVs."""
    print("Consolidating real datasets into combined_weekly.csv...")

    fin_path = RAW_DATA_DIR / "combined_finance.csv"
    trade_path = RAW_DATA_DIR / "combined_trade_alerts.csv"
    gt_path = RAW_DATA_DIR / "combined_ground_truth.csv"
    vix_path = RAW_DATA_DIR / "macro_vix.csv"
    gdelt_path = RAW_DATA_DIR / "combined_gdelt.csv"

    for p in (fin_path, trade_path, gt_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing required raw dataset: {p}")

    df_fin = pd.read_csv(fin_path, parse_dates=["date"])
    df_trade = pd.read_csv(trade_path, parse_dates=["date"])
    df_gt = pd.read_csv(gt_path, parse_dates=["date"])

    df_combined = pd.merge(df_fin, df_trade, on=["date", "resource"], how="left")
    df_combined = pd.merge(df_combined, df_gt, on=["date", "resource"], how="left")

    if vix_path.exists():
        df_vix = pd.read_csv(vix_path, parse_dates=["date"]).sort_values("date")
        df_combined = pd.merge_asof(
            df_combined.sort_values("date"),
            df_vix[["date", "vix_close"]],
            on="date",
            direction="backward",
        )
    else:
        df_combined["vix_close"] = 20.0

    # Include GDELT only when valid non-null news records exist
    if gdelt_path.exists():
        df_gdelt = pd.read_csv(gdelt_path, parse_dates=["date"])
        if df_gdelt["news_volume"].notna().sum() > 0:
            df_combined = pd.merge(df_combined, df_gdelt, on=["date", "resource"], how="left")
            df_combined["news_volume"] = df_combined["news_volume"].fillna(0.0)
            df_combined["news_sentiment"] = df_combined["news_sentiment"].fillna(0.0)

    df_combined = df_combined.sort_values(["resource", "date"]).reset_index(drop=True)
    df_combined["price"] = df_combined.groupby("resource")["price"].ffill()
    df_combined["volume"] = df_combined.groupby("resource")["volume"].ffill().fillna(0.0)
    df_combined["vix_close"] = df_combined["vix_close"].ffill().bfill()

    for col in ["trade_restriction_active", "export_restriction_active", "policy_shock_active", "disruption_active"]:
        if col in df_combined.columns:
            df_combined[col] = df_combined[col].fillna(0).astype(int)
    if "event_severity" in df_combined.columns:
        df_combined["event_severity"] = df_combined["event_severity"].fillna(0.0)

    out_path = RAW_DATA_DIR / "combined_weekly.csv"
    df_combined.to_csv(out_path, index=False)

    # Keep per-resource weekly CSVs synchronized
    for res in RESOURCES:
        res_df = df_combined[df_combined["resource"] == res]
        res_df.to_csv(RAW_DATA_DIR / f"{res}_weekly.csv", index=False)

    print(f"Consolidation complete: {len(df_combined)} rows saved to {out_path.name}")
    return df_combined


if __name__ == "__main__":
    consolidate()
