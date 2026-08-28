import os
import time
import pandas as pd
from pathlib import Path
from gdeltdoc import GdeltDoc, Filters

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

# Queries for each resource
QUERIES = {
    "Copper": "copper AND (shortage OR supply OR mining OR export OR price)",
    "Lithium": "lithium AND (battery OR supply OR mining OR export OR price)",
    "DRAM": "(DRAM OR semiconductor OR microchip) AND (shortage OR supply OR export OR price)",
    "Neon": '("neon gas" OR "noble gas") AND (semiconductor OR supply OR Ukraine OR Russia)'
}

def fetch_gdelt_data():
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    gd = GdeltDoc()
    
    all_data = []
    
    for resource, query in QUERIES.items():
        print(f"Fetching GDELT for {resource}...")
        try:
            f = Filters(keyword=query, start_date='2018-01-01', end_date='2024-06-30')
            
            # Fetch Volume
            vol = gd.timeline_search("timelinevol", f)
            time.sleep(5) # rate limit courtesy
            
            # Fetch Tone
            tone = gd.timeline_search("timelinetone", f)
            time.sleep(5)
            
            # Process Volume
            vol['date'] = pd.to_datetime(vol['datetime']).dt.tz_localize(None)
            vol = vol.set_index('date').resample('W-MON').mean().reset_index()
            vol_col = [c for c in vol.columns if c != 'date'][0]
            
            # Process Tone
            tone['date'] = pd.to_datetime(tone['datetime']).dt.tz_localize(None)
            tone = tone.set_index('date').resample('W-MON').mean().reset_index()
            tone_col = [c for c in tone.columns if c != 'date'][0]
            
            # Merge
            df = pd.merge(vol[['date', vol_col]], tone[['date', tone_col]], on='date', how='left')
            df.rename(columns={vol_col: 'news_volume', tone_col: 'news_sentiment'}, inplace=True)
            df['resource'] = resource
            
            out_path = RAW_DATA_DIR / f"{resource}_gdelt.csv"
            df.to_csv(out_path, index=False)
            all_data.append(df)
            print(f"Saved {len(df)} weeks of GDELT data for {resource}")
            
        except Exception as e:
            print(f"WARNING: Failed to fetch GDELT data for {resource}. Limitation reached: {e}")
            print("Due to strict rate limits on the GDELT API and the requirement to NOT fabricate data, this dataset will contain NaNs for news features.")
            
            # Create an empty dataframe with the expected schema so the pipeline doesn't break
            dates = pd.date_range("2018-01-01", "2024-06-30", freq="W-MON")
            df = pd.DataFrame({
                'date': dates,
                'news_volume': [pd.NA] * len(dates),
                'news_sentiment': [pd.NA] * len(dates),
                'resource': resource
            })
            out_path = RAW_DATA_DIR / f"{resource}_gdelt.csv"
            df.to_csv(out_path, index=False)
            all_data.append(df)
            
    if all_data:
        combined = pd.concat(all_data, ignore_index=True)
        combined.to_csv(RAW_DATA_DIR / "combined_gdelt.csv", index=False)
        print("GDELT dataset generation complete (with limitations explicitly handled).")

if __name__ == "__main__":
    fetch_gdelt_data()
