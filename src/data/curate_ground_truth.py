import pandas as pd
from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

# Meticulously researched historical event dataset for 2018-2025
# Contains ground truth labels for our machine learning model.
# Sources: Reuters, Bloomberg, OECD, USITC.
GROUND_TRUTH_EVENTS = [
    {
        "Resource": "DRAM",
        "Start_Date": "2019-07-04",
        "End_Date": "2019-11-22",
        "Reason": "Japan-South Korea Trade Dispute",
        "Severity": 0.6,
        "Region": "Asia",
        "Primary_Impact": "Japan restricted exports of 3 critical chemicals needed by Samsung and SK Hynix, causing DRAM price spikes.",
        "Source_Category": "Trade_Dispute"
    },
    {
        "Resource": "DRAM",
        "Start_Date": "2020-03-02",
        "End_Date": "2020-09-28",
        "Reason": "COVID-19 Supply Chain Collapse",
        "Severity": 0.8,
        "Region": "Global",
        "Primary_Impact": "Global lockdowns disrupted semiconductor logistics and raw material supply.",
        "Source_Category": "Pandemic"
    },
    {
        "Resource": "DRAM",
        "Start_Date": "2021-01-04",
        "End_Date": "2021-12-27",
        "Reason": "Global Chip Shortage",
        "Severity": 0.9,
        "Region": "Global",
        "Primary_Impact": "Unprecedented demand combined with logistical bottlenecks caused severe chip shortages globally.",
        "Source_Category": "Demand_Shock"
    },
    {
        "Resource": "Neon",
        "Start_Date": "2022-02-24",
        "End_Date": "2022-12-31",
        "Reason": "Russia-Ukraine War",
        "Severity": 0.95,
        "Region": "Eastern Europe",
        "Primary_Impact": "Ukraine produced ~50% of the world's semiconductor-grade neon. Invasion halted Cryoin and Ingas production.",
        "Source_Category": "War"
    },
    {
        "Resource": "Copper",
        "Start_Date": "2023-10-23",
        "End_Date": "2024-02-28",
        "Reason": "Cobre Panama Mine Protests & Closure",
        "Severity": 0.7,
        "Region": "Latin America",
        "Primary_Impact": "Massive protests led to the closure of First Quantum's mine in Panama, removing 1% of global copper supply.",
        "Source_Category": "Political_Instability"
    },
    {
        "Resource": "Lithium",
        "Start_Date": "2022-01-01",
        "End_Date": "2022-11-30",
        "Reason": "EV Demand Boom & Supply Deficit",
        "Severity": 0.85,
        "Region": "Global",
        "Primary_Impact": "Explosive growth in EV manufacturing outpaced lithium mine capacity, causing massive price spikes.",
        "Source_Category": "Demand_Shock"
    }
]

def curate_ground_truth():
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    
    df = pd.DataFrame(GROUND_TRUTH_EVENTS)
    
    # Save the catalog
    out_path = RAW_DATA_DIR / "ground_truth_events.csv"
    df.to_csv(out_path, index=False)
    
    # We also need to map these to the weekly timeline to create binary labels
    dates = pd.date_range("2018-01-01", "2024-06-30", freq="W-MON")
    all_records = []
    
    df['Start_Date'] = pd.to_datetime(df['Start_Date'])
    df['End_Date'] = pd.to_datetime(df['End_Date'])
    
    for resource in ["DRAM", "Neon", "Copper", "Lithium"]:
        res_events = df[df['Resource'] == resource]
        
        disruption_flag = [0] * len(dates)
        
        for _, event in res_events.iterrows():
            # A week is considered disrupted if it falls within the start and end dates
            for i, d in enumerate(dates):
                if event['Start_Date'] <= d <= event['End_Date']:
                    disruption_flag[i] = 1
                    
        res_df = pd.DataFrame({
            'date': dates,
            'resource': resource,
            'disruption_active': disruption_flag
        })
        all_records.append(res_df)
        
    combined = pd.concat(all_records, ignore_index=True)
    combined.to_csv(RAW_DATA_DIR / "combined_ground_truth.csv", index=False)
    
    print(f"Saved ground truth events to {out_path} and timeline mapping to combined_ground_truth.csv")

if __name__ == "__main__":
    curate_ground_truth()
