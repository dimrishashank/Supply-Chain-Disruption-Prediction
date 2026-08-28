"""
Price Feature Extraction
========================
Derives technical price indicators per resource from raw weekly price data.

Features generated:
    - price_ma_7, price_ma_30         : Rolling moving averages
    - price_change_7d, price_change_30d : Percentage price change
    - price_volatility_14d, price_volatility_30d : Rolling standard deviation
    - price_momentum                  : (MA7 - MA30) / MA30
    - price_acceleration              : Week-over-week change in price_change_7d
"""

from __future__ import annotations

import pandas as pd
import numpy as np

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from config.settings import PRICE_FEATURES


def extract_price_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute price-derived features for each resource in *df*.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain at least ``date``, ``resource``, and ``price`` columns.
        The dataframe should be sorted by ``(resource, date)``.

    Returns
    -------
    pd.DataFrame
        Copy of *df* with the following columns appended:
        ``price_ma_7``, ``price_ma_30``, ``price_change_7d``,
        ``price_change_30d``, ``price_volatility_14d``,
        ``price_volatility_30d``, ``price_momentum``,
        ``price_acceleration``.

    Notes
    -----
    Rolling calculations are performed **per resource** so that each
    resource's history is treated independently.  Rows at the beginning
    of each resource's time-series will have NaN for features that
    require a look-back window longer than the available history.
    """

    required = {"date", "resource", "price"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    out = df.copy()
    out = out.sort_values(["resource", "date"]).reset_index(drop=True)

    ma_windows: list[int] = PRICE_FEATURES["ma_windows"]          # [7, 30]
    vol_windows: list[int] = PRICE_FEATURES["volatility_windows"]  # [14, 30]
    chg_windows: list[int] = PRICE_FEATURES["change_windows"]      # [7, 30]

    grouped = out.groupby("resource")["price"]

    # ── Moving averages ─────────────────────────────────────────
    for w in ma_windows:
        out[f"price_ma_{w}"] = grouped.transform(
            lambda s: s.rolling(window=w, min_periods=1).mean()
        )

    # ── Price change (%) ────────────────────────────────────────
    for w in chg_windows:
        out[f"price_change_{w}d"] = grouped.transform(
            lambda s: s.pct_change(periods=w) * 100.0
        )

    # ── Price volatility (rolling std) ──────────────────────────
    for w in vol_windows:
        out[f"price_volatility_{w}d"] = grouped.transform(
            lambda s: s.rolling(window=w, min_periods=2).std()
        )

    # ── Momentum: (MA7 - MA30) / MA30 ──────────────────────────
    ma7_col = f"price_ma_{ma_windows[0]}"   # price_ma_7
    ma30_col = f"price_ma_{ma_windows[1]}"  # price_ma_30
    out["price_momentum"] = np.where(
        out[ma30_col] != 0,
        (out[ma7_col] - out[ma30_col]) / out[ma30_col],
        0.0,
    )

    # ── Acceleration: WoW change in price_change_7d ─────────────
    chg_7d_col = f"price_change_{chg_windows[0]}d"  # price_change_7d
    out["price_acceleration"] = out.groupby("resource")[chg_7d_col].transform(
        lambda s: s.diff()
    )

    return out
