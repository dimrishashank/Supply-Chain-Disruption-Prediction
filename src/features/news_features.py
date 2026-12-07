"""
News & Sentiment Feature Extraction
===================================
Derives rolling news intensity features only when real non-null news
records exist; avoids injecting dead all-zero dummy columns.
"""

from __future__ import annotations

import pandas as pd

_INTENSITY_WINDOW = 4


def extract_news_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute news features if valid non-null GDELT data is present."""
    out = df.copy()
    has_news = (
        "news_volume" in out.columns
        and "news_sentiment" in out.columns
        and out["news_volume"].notna().sum() > 0
    )
    if not has_news:
        return out

    vol = out["news_volume"].fillna(0.0)
    out["news_volume"] = vol
    out["news_sentiment"] = out["news_sentiment"].fillna(0.0)

    def _calc_intensity(group: pd.Series) -> pd.Series:
        rm = group.rolling(window=_INTENSITY_WINDOW, min_periods=1).mean()
        return group / (rm + 1e-6)

    if "resource" in out.columns:
        out["news_intensity"] = out.groupby("resource")["news_volume"].transform(_calc_intensity)
    else:
        out["news_intensity"] = _calc_intensity(vol)
    out["news_intensity"] = out["news_intensity"].fillna(1.0)
    return out
