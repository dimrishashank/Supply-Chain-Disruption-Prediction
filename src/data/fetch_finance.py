"""
Market & Macro Data Ingestion (Yahoo Finance)
=============================================
Fetches weekly (W-MON) commodity/proxy price & volume series plus the
CBOE Volatility Index (^VIX), with automatic offline cache fallback.
"""

from __future__ import annotations

import sys
import os
from pathlib import Path
import pandas as pd
import yfinance as yf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config.settings import (
    RAW_DATA_DIR, TICKERS, MACRO_TICKER, DATA_START_DATE, DATA_END_DATE, FREQUENCY,
)


def _flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = [col[0] for col in df.columns]
    return df


def fetch_vix_data() -> pd.DataFrame:
    """Fetch weekly CBOE Volatility Index (^VIX) or fall back to cached CSV."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    vix_path = RAW_DATA_DIR / "macro_vix.csv"
    try:
        df = yf.download(MACRO_TICKER, start=DATA_START_DATE, end=DATA_END_DATE, progress=False)
        if not df.empty:
            df = _flatten_columns(df)
            weekly = df[["Close"]].resample(FREQUENCY).last().ffill().dropna().reset_index()
            weekly.rename(columns={"Date": "date", "Close": "vix_close"}, inplace=True)
            weekly.to_csv(vix_path, index=False)
            print(f"Saved {len(weekly)} weekly VIX records to {vix_path.name}")
            return weekly
    except Exception as exc:
        print(f"WARNING: VIX download failed ({exc}); checking local cache.")

    if vix_path.exists():
        return pd.read_csv(vix_path, parse_dates=["date"])
    return pd.DataFrame(columns=["date", "vix_close"])


def fetch_yfinance_data() -> pd.DataFrame:
    """Fetch weekly market series for all resources and cache locally."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    fetch_vix_data()

    all_data = []
    for resource, ticker in TICKERS.items():
        out_path = RAW_DATA_DIR / f"{resource}_finance.csv"
        fetched = None
        try:
            print(f"Fetching {ticker} for {resource}...")
            df = yf.download(ticker, start=DATA_START_DATE, end=DATA_END_DATE, progress=False)
            if not df.empty:
                df = _flatten_columns(df)
                weekly = df.resample(FREQUENCY).agg({"Close": "last", "Volume": "sum"}).dropna()
                weekly = weekly.reset_index()
                weekly.rename(columns={"Date": "date", "Close": "price", "Volume": "volume"}, inplace=True)
                weekly["resource"] = resource
                weekly.to_csv(out_path, index=False)
                fetched = weekly
                print(f"Saved {len(weekly)} rows to {out_path.name}")
        except Exception as exc:
            print(f"WARNING: Failed to fetch {ticker} ({exc}); checking cache.")

        if fetched is None and out_path.exists():
            fetched = pd.read_csv(out_path, parse_dates=["date"])
            print(f"Loaded cached {len(fetched)} rows from {out_path.name}")

        if fetched is not None:
            all_data.append(fetched)

    if not all_data:
        combined_path = RAW_DATA_DIR / "combined_finance.csv"
        if combined_path.exists():
            return pd.read_csv(combined_path, parse_dates=["date"])
        raise RuntimeError("Unable to fetch or load any finance data.")

    combined = pd.concat(all_data, ignore_index=True)
    combined.to_csv(RAW_DATA_DIR / "combined_finance.csv", index=False)
    print(f"Saved combined finance dataset ({len(combined)} rows).")
    return combined


if __name__ == "__main__":
    fetch_yfinance_data()
