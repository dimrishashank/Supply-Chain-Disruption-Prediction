import os
import pandas as pd
import yfinance as yf
from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

# We map our resources to Yahoo Finance tickers as proxies
TICKERS = {
    "Copper": "HG=F",  # Copper futures
    "Lithium": "LIT",  # Global X Lithium ETF
    "DRAM": "MU",      # Micron Technology
    "Neon": "LIN"      # Linde plc
}

START_DATE = "2018-01-01"
END_DATE = "2024-06-30"

def fetch_yfinance_data():
    """Fetch weekly price data from yfinance for our resources."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    
    all_data = []
    
    for resource, ticker in TICKERS.items():
        print(f"Fetching {ticker} for {resource}...")
        df = yf.download(ticker, start=START_DATE, end=END_DATE, progress=False)
        
        if df.empty:
            print(f"WARNING: No data found for {ticker}")
            continue
            
        # Flatten multiindex if present (yfinance sometimes returns multiindex columns)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [col[0] for col in df.columns]
            
        # We want weekly data anchored on Monday to match our schema
        df = df.resample('W-MON').agg({
            'Close': 'last',
            'Volume': 'sum'
        }).dropna()
        
        df = df.reset_index()
        df.rename(columns={'Date': 'date', 'Close': 'price', 'Volume': 'volume'}, inplace=True)
        df['resource'] = resource
        
        # Normalize the price column so the scale matches our assumptions, 
        # or we just use raw price. The feature pipeline will compute % changes anyway.
        
        output_path = RAW_DATA_DIR / f"{resource}_finance.csv"
        df.to_csv(output_path, index=False)
        print(f"Saved {len(df)} rows to {output_path}")
        
        all_data.append(df)
        
    # Also save a combined finance dataset for debugging
    if all_data:
        combined = pd.concat(all_data, ignore_index=True)
        combined.to_csv(RAW_DATA_DIR / "combined_finance.csv", index=False)
        print("Successfully generated all finance datasets.")

if __name__ == "__main__":
    fetch_yfinance_data()
