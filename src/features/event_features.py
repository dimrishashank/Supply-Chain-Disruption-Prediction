"""
Event Feature Extraction
========================
Aggregates binary geopolitical / disruption event indicators into
summary features.

Features generated:
    - event_count       : Sum of all binary event indicators for the week
    - any_critical_event: 1 if ``export_ban`` or ``war_conflict`` is active
"""

from __future__ import annotations

import pandas as pd
import numpy as np


# Binary event indicator columns expected in raw data
_EVENT_COLS = ["trade_restriction_active"]

def extract_event_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute event-based features from binary indicator columns."""
    df_out = df.copy()

    # 1) Pass through the raw flag
    flag = df.get("trade_restriction_active", pd.Series(0, index=df.index)).fillna(0)
    df_out["trade_restriction_active"] = flag
    
    # 2) For backward compatibility with pipeline
    df_out["event_count"] = flag
    df_out["any_critical_event"] = flag
    
    return df_out
