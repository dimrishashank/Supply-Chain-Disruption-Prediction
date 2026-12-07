"""
Trade Policy & Geopolitical Alert Curation
==========================================
Maps documented Global Trade Alert (GTA) and export-control interventions
onto the weekly commodity timeline.
"""

from __future__ import annotations

import sys
import os
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config.settings import RAW_DATA_DIR, RESOURCES, DATA_START_DATE, FREQUENCY

TRADE_ALERTS = [
    {
        "date": "2019-07-01",
        "resource": "DRAM",
        "intervention": "export_restriction",
        "country": "Japan",
        "description": "Japan restricts exports of semiconductor chemicals to South Korea.",
        "gta_id": "GTA-2019-07-JP-KR",
    },
    {
        "date": "2023-08-01",
        "resource": "DRAM",
        "intervention": "export_restriction",
        "country": "China",
        "description": "China enforces export controls on gallium and germanium.",
        "gta_id": "GTA-2023-08-CN",
    },
    {
        "date": "2022-03-01",
        "resource": "Neon",
        "intervention": "war_conflict_export_halt",
        "country": "Ukraine",
        "description": "Ukraine halts Neon gas purification and exports following invasion.",
        "gta_id": "GTA-2022-03-UA",
    },
    {
        "date": "2022-06-01",
        "resource": "Neon",
        "intervention": "export_restriction",
        "country": "Russia",
        "description": "Russia restricts exports of noble gases including Neon.",
        "gta_id": "GTA-2022-06-RU",
    },
    {
        "date": "2023-12-01",
        "resource": "Copper",
        "intervention": "mine_closure",
        "country": "Panama",
        "description": "Panama Supreme Court halts Cobre Panama copper mine operations.",
        "gta_id": "GTA-2023-12-PA",
    },
    {
        "date": "2023-04-20",
        "resource": "Lithium",
        "intervention": "nationalization_policy",
        "country": "Chile",
        "description": "Chile announces state-led lithium nationalization framework.",
        "gta_id": "GTA-2023-04-CL",
    },
    {
        "date": "2023-12-01",
        "resource": "Lithium",
        "intervention": "export_restriction",
        "country": "China",
        "description": "China tightens export controls on graphite battery materials.",
        "gta_id": "GTA-2023-12-CN-BATT",
    },
]


def curate_trade_alerts() -> pd.DataFrame:
    """Map GTA trade interventions into weekly active indicator flags."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(TRADE_ALERTS)
    df["date"] = pd.to_datetime(df["date"])

    dates = pd.date_range(DATA_START_DATE, "2024-07-01", freq=FREQUENCY)
    all_records = []

    for resource in RESOURCES:
        res_alerts = df[df["resource"] == resource]
        restriction_flag = [0] * len(dates)
        export_flag = [0] * len(dates)
        policy_shock_flag = [0] * len(dates)

        for _, alert in res_alerts.iterrows():
            alert_date = alert["date"]
            itype = alert["intervention"]
            for i, d in enumerate(dates):
                if alert_date <= d <= alert_date + pd.Timedelta(weeks=12):
                    restriction_flag[i] = 1
                    if "export" in itype:
                        export_flag[i] = 1
                    if itype in ("mine_closure", "nationalization_policy", "war_conflict_export_halt"):
                        policy_shock_flag[i] = 1

        all_records.append(pd.DataFrame({
            "date": dates,
            "resource": resource,
            "trade_restriction_active": restriction_flag,
            "export_restriction_active": export_flag,
            "policy_shock_active": policy_shock_flag,
        }))

    combined = pd.concat(all_records, ignore_index=True)
    combined.to_csv(RAW_DATA_DIR / "combined_trade_alerts.csv", index=False)
    print(f"Saved {len(combined)} rows of curated GTA trade alerts.")
    return combined


if __name__ == "__main__":
    curate_trade_alerts()
