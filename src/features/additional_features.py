"""
Supply Concentration & Causal Historical Features
=================================================
Computes static country supply concentration and strictly causal
lagged disruption history (>= 4 weeks prior so ongoing event state
at t-1 does not leak into the 4-week forecast horizon).
"""

from __future__ import annotations

import sys
import os
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from config.settings import COUNTRY_CONCENTRATION, LABEL_HORIZON_WEEKS


def extract_additional_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute country concentration and lagged (t - 4w) disruption history."""
    out = df.copy()
    out = out.sort_values(["resource", "date"]).reset_index(drop=True)

    out["country_concentration"] = out["resource"].apply(
        lambda r: float(COUNTRY_CONCENTRATION.get(r, {}).get("concentration", 0.5))
    )

    if "disruption_active" in out.columns:
        lag = LABEL_HORIZON_WEEKS  # Shift by full 4-week horizon to avoid persistence leakage

        def _past_count(s: pd.Series) -> pd.Series:
            return s.shift(lag).fillna(0).cumsum()

        def _trailing_rate(s: pd.Series) -> pd.Series:
            return s.shift(lag).fillna(0).rolling(window=26, min_periods=1).mean()

        def _weeks_since_last(s: pd.Series) -> pd.Series:
            lagged = s.shift(lag).fillna(0).to_numpy()
            res = []
            since = 52
            for val in lagged:
                if val >= 1:
                    since = lag
                else:
                    since = min(since + 1, 104)
                res.append(since)
            return pd.Series(res, index=s.index)

        out["past_disruption_weeks"] = out.groupby("resource")["disruption_active"].transform(_past_count)
        out["historical_risk_score"] = out.groupby("resource")["disruption_active"].transform(_trailing_rate)
        out["time_since_last_disruption"] = out.groupby("resource")["disruption_active"].transform(_weeks_since_last)
    else:
        out["past_disruption_weeks"] = 0.0
        out["historical_risk_score"] = 0.0
        out["time_since_last_disruption"] = 52

    return out
