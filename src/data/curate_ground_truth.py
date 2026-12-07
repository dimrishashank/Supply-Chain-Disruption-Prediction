"""
Historical Ground Truth Curation
================================
Synchronizes historical disruption event records from config.settings
into JSON catalog, summary CSV, and weekly timeline ground truth.
"""

from __future__ import annotations

import json
import sys
import os
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config.settings import (
    RAW_DATA_DIR, EVENTS_DATA_DIR, DISRUPTION_EVENTS, RESOURCES,
    DATA_START_DATE, DATA_END_DATE, FREQUENCY,
)


def curate_ground_truth() -> pd.DataFrame:
    """Export disruption catalog and weekly active disruption timeline."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    EVENTS_DATA_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Sync events/disruption_catalog.json
    catalog_records = [
        {
            "id": evt["id"],
            "start_date": evt["start"],
            "end_date": evt["end"],
            "resources_affected": evt["resources"],
            "description": evt["description"],
            "severity": evt["severity"],
            "event_flags": evt.get("event_flags", {}),
        }
        for evt in DISRUPTION_EVENTS
    ]
    with open(EVENTS_DATA_DIR / "disruption_catalog.json", "w", encoding="utf-8") as f:
        json.dump(catalog_records, f, indent=2)

    # 2. Export human-readable ground_truth_events.csv
    flat_rows = []
    for evt in DISRUPTION_EVENTS:
        for res in evt["resources"]:
            flat_rows.append({
                "Resource": res,
                "Start_Date": evt["start"],
                "End_Date": evt["end"],
                "Reason": evt["description"],
                "Severity": evt["severity"],
            })
    df_events = pd.DataFrame(flat_rows)
    df_events.to_csv(RAW_DATA_DIR / "ground_truth_events.csv", index=False)

    # 3. Map to Monday-anchored weekly timeline matching market data
    dates = pd.date_range(DATA_START_DATE, "2024-07-01", freq=FREQUENCY)
    df_events["Start_Date"] = pd.to_datetime(df_events["Start_Date"])
    df_events["End_Date"] = pd.to_datetime(df_events["End_Date"])

    all_records = []
    for resource in RESOURCES:
        res_events = df_events[df_events["Resource"] == resource]
        disruption_flag = [0] * len(dates)
        severity_vals = [0.0] * len(dates)

        for _, event in res_events.iterrows():
            for i, d in enumerate(dates):
                if event["Start_Date"] <= d <= event["End_Date"]:
                    disruption_flag[i] = 1
                    severity_vals[i] = max(severity_vals[i], float(event["Severity"]))

        all_records.append(pd.DataFrame({
            "date": dates,
            "resource": resource,
            "disruption_active": disruption_flag,
            "event_severity": severity_vals,
        }))

    combined = pd.concat(all_records, ignore_index=True)
    combined.to_csv(RAW_DATA_DIR / "combined_ground_truth.csv", index=False)
    print(f"Saved ground truth timeline ({len(combined)} rows) to combined_ground_truth.csv")
    return combined


if __name__ == "__main__":
    curate_ground_truth()
