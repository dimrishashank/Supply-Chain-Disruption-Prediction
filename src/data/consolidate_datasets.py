import pandas as pd
from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

def consolidate():
    print("Consolidating datasets into combined_weekly.csv...")
    
    # 1. Finance Data
    fin_path = RAW_DATA_DIR / "combined_finance.csv"
    if fin_path.exists():
        df_fin = pd.read_csv(fin_path, parse_dates=['date'])
    else:
        raise FileNotFoundError(f"{fin_path} missing. Run fetch_finance.py first.")
        
    # 2. GDELT Data
    gdelt_path = RAW_DATA_DIR / "combined_gdelt.csv"
    if gdelt_path.exists():
        df_gdelt = pd.read_csv(gdelt_path, parse_dates=['date'])
    else:
        raise FileNotFoundError(f"{gdelt_path} missing. Run fetch_gdelt.py first.")
        
    # 3. Trade Alerts Data
    trade_path = RAW_DATA_DIR / "combined_trade_alerts.csv"
    if trade_path.exists():
        df_trade = pd.read_csv(trade_path, parse_dates=['date'])
    else:
        raise FileNotFoundError(f"{trade_path} missing. Run curate_trade_alerts.py first.")
        
    # 4. Ground Truth Data (This acts as the 'event' or 'disruption' label)
    gt_path = RAW_DATA_DIR / "combined_ground_truth.csv"
    if gt_path.exists():
        df_gt = pd.read_csv(gt_path, parse_dates=['date'])
    else:
        raise FileNotFoundError(f"{gt_path} missing. Run curate_ground_truth.py first.")
        
    # Merge them all
    df_combined = pd.merge(df_fin, df_gdelt, on=['date', 'resource'], how='left')
    df_combined = pd.merge(df_combined, df_trade, on=['date', 'resource'], how='left')
    df_combined = pd.merge(df_combined, df_gt, on=['date', 'resource'], how='left')
    
    # Forward fill or fillna where appropriate
    # For price/volume, we forward fill to handle trading holidays
    df_combined['price'] = df_combined.groupby('resource')['price'].ffill()
    df_combined['volume'] = df_combined.groupby('resource')['volume'].ffill()
    
    # For boolean flags, fillna with 0
    df_combined['trade_restriction_active'] = df_combined['trade_restriction_active'].fillna(0)
    df_combined['disruption_active'] = df_combined['disruption_active'].fillna(0)
    
    # For news sentiment/volume (which may be NaN due to GDELT rate limits)
    # The ML pipeline will handle these NaNs natively if we use XGBoost/FT-Transformer.
    # However, to be safe, we can fill missing volume with 0, and sentiment with 0 (neutral).
    df_combined['news_volume'] = df_combined['news_volume'].fillna(0)
    df_combined['news_sentiment'] = df_combined['news_sentiment'].fillna(0)
    
    # Sort
    df_combined = df_combined.sort_values(by=['resource', 'date']).reset_index(drop=True)
    
    out_path = RAW_DATA_DIR / "combined_weekly.csv"
    df_combined.to_csv(out_path, index=False)
    print(f"Consolidation complete! Saved {len(df_combined)} rows to {out_path}.")
    print("Columns:", df_combined.columns.tolist())

if __name__ == "__main__":
    consolidate()
