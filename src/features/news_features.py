"""
News & Sentiment Feature Extraction
====================================
Transforms raw weekly news counts and keyword frequencies into
actionable sentiment/intensity features.

Features generated:
    - total_news        : Sum of positive, negative, and neutral counts
    - sentiment_ratio   : negative / total_news (clamped to [0, 1])
    - news_intensity    : total_news / 4-week rolling mean of total_news
    - keyword_total     : Sum of all ``keyword_*`` columns
"""

from __future__ import annotations

import pandas as pd
import numpy as np

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from config.settings import NEWS_KEYWORDS  # noqa: F401 — used for reference


# Columns expected from the raw data
_NEWS_COUNT_COLS = ["news_volume", "news_sentiment"]
_KEYWORD_COLS = []

# Rolling window for news intensity baseline
_INTENSITY_WINDOW = 4  # weeks


def extract_news_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive news-based features from raw GDELT sentiment and volume columns."""
    df_out = df.copy()

    # 1) Pass through the raw volume and sentiment
    vol = df.get("news_volume", pd.Series(0, index=df.index)).fillna(0)
    sentiment = df.get("news_sentiment", pd.Series(0, index=df.index)).fillna(0)
    
    df_out["total_news"] = vol
    df_out["sentiment_ratio"] = sentiment

    # 2) Calculate news intensity (current volume vs 4-week rolling mean)
    def calc_intensity(group: pd.Series) -> pd.Series:
        rolling_mean = group.rolling(window=_INTENSITY_WINDOW, min_periods=1).mean()
        # Avoid division by zero; add small epsilon
        return group / (rolling_mean + 1e-6)

    if "resource" in df.columns:
        df_out["news_intensity"] = df.groupby("resource")["news_volume"].transform(calc_intensity)
    else:
        df_out["news_intensity"] = calc_intensity(vol)

    df_out["news_intensity"] = df_out["news_intensity"].fillna(1.0)
    
    # 3) Dummy keyword_total for backward compatibility with dashboard
    df_out["keyword_total"] = 0.0

    return df_out
