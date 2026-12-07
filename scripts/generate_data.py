"""
Supply Chain Disruption Prediction — Real-Data Ingestion & Feature Pipeline
===========================================================================
End-to-end data pipeline:
  1. Curate documented historical disruption catalog (ground truth)
  2. Curate Global Trade Alert (GTA) intervention flags
  3. Fetch/load weekly Yahoo Finance market proxies + CBOE VIX macro index
  4. Consolidate into combined_weekly.csv and per-resource CSVs
  5. Engineer causal weekly features and 4-week early-warning labels

Usage:
    python scripts/generate_data.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from src.data.curate_ground_truth import curate_ground_truth
from src.data.curate_trade_alerts import curate_trade_alerts
from src.data.fetch_finance import fetch_yfinance_data
from src.data.consolidate_datasets import consolidate
from src.labels.label_generator import build_labeled_dataset


def run_data_pipeline() -> None:
    print("=" * 60)
    print("  Supply Chain Disruption Prediction — Data Pipeline")
    print("=" * 60)

    print("\n[1/5] Curating historical disruption ground truth...")
    curate_ground_truth()

    print("\n[2/5] Curating Global Trade Alert interventions...")
    curate_trade_alerts()

    print("\n[3/5] Fetching Yahoo Finance market proxies & CBOE VIX...")
    fetch_yfinance_data()

    print("\n[4/5] Consolidating weekly multi-commodity dataset...")
    consolidate()

    print("\n[5/5] Engineering features and 4-week look-ahead labels...")
    build_labeled_dataset()

    print("\nData pipeline complete.")


if __name__ == "__main__":
    run_data_pipeline()
