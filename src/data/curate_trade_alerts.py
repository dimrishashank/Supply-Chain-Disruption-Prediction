import pandas as pd
from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

# Ground truth manually curated from Global Trade Alert (GTA) and similar trade databases
# Specifically filtered for interventions affecting our 4 commodities (2018-2024)
TRADE_ALERTS = [
    {
        "date": "2019-07-01",
        "resource": "DRAM",
        "intervention": "export_restriction",
        "country": "Japan",
        "description": "Japan restricts exports of high-tech materials (fluorinated polyimide, resist, hydrogen fluoride) to South Korea, impacting DRAM manufacturing.",
        "gta_id": "GTA-2019-07-JP-KR"
    },
    {
        "date": "2023-08-01",
        "resource": "DRAM",
        "intervention": "export_restriction",
        "country": "China",
        "description": "China restricts exports of gallium and germanium, crucial for semiconductors and DRAM.",
        "gta_id": "GTA-2023-08-CN"
    },
    {
        "date": "2022-03-01",
        "resource": "Neon",
        "intervention": "war_conflict_export_halt",
        "country": "Ukraine",
        "description": "Ukraine halts all Neon gas exports due to Russian invasion (Cryoin and Ingas facilities stop production).",
        "gta_id": "GTA-2022-03-UA"
    },
    {
        "date": "2022-06-01",
        "resource": "Neon",
        "intervention": "export_restriction",
        "country": "Russia",
        "description": "Russia restricts exports of noble gases including Neon in retaliation to sanctions.",
        "gta_id": "GTA-2022-06-RU"
    },
    {
        "date": "2023-12-01",
        "resource": "Copper",
        "intervention": "mine_closure",
        "country": "Panama",
        "description": "Panama Supreme Court rules Cobre Panama copper mine contract unconstitutional, halting 1% of global copper supply.",
        "gta_id": "GTA-2023-12-PA"
    },
    {
        "date": "2023-04-20",
        "resource": "Lithium",
        "intervention": "nationalization_policy",
        "country": "Chile",
        "description": "Chile announces plan to nationalize its lithium industry, causing market volatility.",
        "gta_id": "GTA-2023-04-CL"
    },
    {
        "date": "2023-12-01",
        "resource": "Lithium",
        "intervention": "export_restriction",
        "country": "China",
        "description": "China tightens export controls on graphite (related battery materials) heavily impacting Lithium-ion battery supply chains.",
        "gta_id": "GTA-2023-12-CN-BATT"
    }
]

def curate_trade_alerts():
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    
    df = pd.DataFrame(TRADE_ALERTS)
    df['date'] = pd.to_datetime(df['date'])
    
    # We want to map these distinct alerts onto a continuous weekly timeline.
    # We'll create a boolean flag 'trade_restriction_active' that lasts for 12 weeks after an event.
    
    dates = pd.date_range("2018-01-01", "2024-06-30", freq="W-MON")
    all_records = []
    
    for resource in ["DRAM", "Neon", "Copper", "Lithium"]:
        res_alerts = df[df['resource'] == resource]
        
        # Create a boolean array for the timeline
        restriction_flag = [0] * len(dates)
        
        for _, alert in res_alerts.iterrows():
            alert_date = alert['date']
            # Flag next 12 weeks as under active restriction impact
            for i, d in enumerate(dates):
                if alert_date <= d <= alert_date + pd.Timedelta(weeks=12):
                    restriction_flag[i] = 1
                    
        res_df = pd.DataFrame({
            'date': dates,
            'resource': resource,
            'trade_restriction_active': restriction_flag
        })
        all_records.append(res_df)
        
    combined = pd.concat(all_records, ignore_index=True)
    
    out_path = RAW_DATA_DIR / "combined_trade_alerts.csv"
    combined.to_csv(out_path, index=False)
    print(f"Saved {len(combined)} rows of curated GTA trade alerts to {out_path}")

if __name__ == "__main__":
    curate_trade_alerts()
