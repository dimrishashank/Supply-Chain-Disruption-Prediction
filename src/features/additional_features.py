"""
Additional Features
===================
Extract country-concentration and historical-risk features.
"""

import numpy as np
import pandas as pd


import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from config.settings import COUNTRY_CONCENTRATION

def extract_additional_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract additional risk features."""
    out = df.copy()

    # 1) Add country concentration from config
    def get_concentration(resource):
        return COUNTRY_CONCENTRATION.get(resource, {}).get("concentration", 0.5)

    if "resource" in df.columns:
        out["country_concentration"] = df["resource"].apply(get_concentration)
    else:
        out["country_concentration"] = 0.5

    # 2) For backward compatibility with pipeline
    out["past_shortages_count"] = 0
    out["avg_severity"] = 0.0
    out["time_since_last_disruption"] = 100
    out["historical_risk_score"] = 0.0

    return out
