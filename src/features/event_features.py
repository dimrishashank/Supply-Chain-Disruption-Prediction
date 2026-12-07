"""
Event & Trade-Intervention Feature Extraction
=============================================
Preserves curated Global Trade Alert (GTA) indicator features without
duplicate/redundant columns.
"""

from __future__ import annotations

import pandas as pd


def extract_event_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute event-based indicators from curated trade-alert columns."""
    out = df.copy()
    for col in ("trade_restriction_active", "export_restriction_active", "policy_shock_active"):
        if col in out.columns:
            out[col] = out[col].fillna(0).astype(int)
        else:
            out[col] = 0
    return out
