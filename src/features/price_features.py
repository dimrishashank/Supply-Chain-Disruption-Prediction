"""
Market & Macro Feature Extraction
=================================
Derives strictly causal weekly technical indicators per resource from
market price, trading volume, and CBOE Volatility Index (^VIX).
"""

from __future__ import annotations

import sys
import os
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config.settings import PRICE_FEATURES


def extract_price_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute causal rolling price, volume, drawdown, and VIX features."""
    required = {"date", "resource", "price"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    out = df.copy()
    out = out.sort_values(["resource", "date"]).reset_index(drop=True)

    ma_windows: list[int] = PRICE_FEATURES["ma_windows"]          # [4, 12]
    vol_windows: list[int] = PRICE_FEATURES["volatility_windows"]  # [4, 12]
    chg_windows: list[int] = PRICE_FEATURES["change_windows"]      # [4, 12]

    grouped_price = out.groupby("resource")["price"]

    # Weekly returns for scale-invariant volatility
    out["_weekly_ret"] = grouped_price.transform(lambda s: s.pct_change())

    for w in ma_windows:
        out[f"price_ma_{w}w"] = grouped_price.transform(
            lambda s: s.rolling(window=w, min_periods=1).mean()
        )

    for w in chg_windows:
        out[f"price_change_{w}w"] = grouped_price.transform(
            lambda s: s.pct_change(periods=w) * 100.0
        )

    for w in vol_windows:
        out[f"price_volatility_{w}w"] = out.groupby("resource")["_weekly_ret"].transform(
            lambda s: s.rolling(window=w, min_periods=2).std() * np.sqrt(52.0) * 100.0
        )

    ma_fast = f"price_ma_{ma_windows[0]}w"
    ma_slow = f"price_ma_{ma_windows[1]}w"
    out["price_momentum"] = np.where(
        out[ma_slow] != 0,
        (out[ma_fast] - out[ma_slow]) / out[ma_slow] * 100.0,
        0.0,
    )

    chg_fast = f"price_change_{chg_windows[0]}w"
    out["price_acceleration"] = out.groupby("resource")[chg_fast].transform(lambda s: s.diff())

    # 12-week drawdown from rolling high (%)
    roll_high = grouped_price.transform(lambda s: s.rolling(window=12, min_periods=1).max())
    out["drawdown_12w"] = np.where(
        roll_high != 0,
        (out["price"] - roll_high) / roll_high * 100.0,
        0.0,
    )

    # Volume spike ratio relative to 4-week rolling mean
    if "volume" in out.columns:
        vol_ma4 = out.groupby("resource")["volume"].transform(
            lambda s: s.rolling(window=4, min_periods=1).mean()
        )
        out["volume_ratio_4w"] = np.where(vol_ma4 > 0, out["volume"] / vol_ma4, 1.0)

    # Macro VIX rolling context
    if "vix_close" in out.columns:
        out["vix_ma_4w"] = out.groupby("resource")["vix_close"].transform(
            lambda s: s.rolling(window=4, min_periods=1).mean()
        )
        out["vix_change_4w"] = out.groupby("resource")["vix_close"].transform(
            lambda s: s.pct_change(periods=4) * 100.0
        )

    out = out.drop(columns=["_weekly_ret"])
    return out
