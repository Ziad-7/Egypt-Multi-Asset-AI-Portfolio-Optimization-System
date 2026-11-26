"""Feature engineering for the Egyptian multi-asset universe.

Addresses the following root causes of low predictive performance:

* **Root Cause #2** -- Raw CSV features (return_lag1/2, macd, rsi, bb_pb)
  have near-zero correlation with next-day returns.  This module adds
  multi-horizon momentum, volatility regime features, and mean-reversion
  z-scores that have higher predictive content at short horizons.
* **Root Cause #3** -- ``return_lag3`` missing from most CSVs.  We generate
  lag3-5 from the return column directly.
* **Root Cause #5** -- MACD histogram is in raw index-point units (scale
  7,293x larger than returns).  We normalize it by a rolling price proxy.
* **Root Cause #12** -- No Egypt-specific features.  We add USD/EGP regime
  distance, inflation momentum, cross-asset spreads, and calendar effects.

All features are computed causally (no future leakage): every value at
time *t* depends only on information available at or before *t*.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Per-asset feature enrichment (no cross-asset information needed)
# ---------------------------------------------------------------------------

def _safe_shift(s: pd.Series, periods: int) -> pd.Series:
    """Shift a series by ``periods`` without introducing future information."""
    return s.shift(periods)


def enrich_single_asset(df: pd.DataFrame) -> pd.DataFrame:
    """Add engineered features to a single-asset DataFrame.

    This function is called per-asset after loading the CSV and is safe to
    call on any asset type.  It gracefully skips features that require
    columns the asset does not have.

    Parameters
    ----------
    df
        Per-asset DataFrame with at least a ``return`` column and a
        DatetimeIndex.
    """
    out = df.copy()

    if "return" not in out.columns:
        return out

    ret = out["return"].astype(float)

    # ---- 1. Missing lagged returns (Root Cause #3) -----------------------
    for lag in range(1, 6):
        col = f"return_lag{lag}"
        if col not in out.columns:
            out[col] = _safe_shift(ret, lag)

    # ---- 2. Multi-horizon momentum (Root Cause #2) -----------------------
    #   Rolling mean returns over 5d, 10d, 21d, 63d windows -- captures
    #   trend at multiple frequencies rather than single-point lags.
    for win in [5, 10, 21, 63]:
        out[f"mom_{win}d"] = ret.rolling(win, min_periods=max(win // 2, 3)).mean()

    # 5d / 21d momentum spread (short-over-medium excess)
    if "mom_5d" in out.columns and "mom_21d" in out.columns:
        out["mom_spread_5_21"] = out["mom_5d"] - out["mom_21d"]

    # ---- 3. Volatility regime features (Root Cause #2) -------------------
    vol_short = ret.rolling(10, min_periods=5).std()
    vol_long = ret.rolling(63, min_periods=30).std()
    out["vol_ratio_10_63"] = vol_short / (vol_long + 1e-9)
    out["vol_zscore"] = (vol_short - vol_long) / (vol_long + 1e-9)

    # Rolling realized vol (annualized) if not already present
    if "rolling_volatility" not in out.columns:
        out["rolling_volatility"] = ret.rolling(20, min_periods=10).std() * np.sqrt(252)

    # Volatility-of-volatility (vol regime stability indicator)
    out["vol_of_vol"] = out["rolling_volatility"].rolling(21, min_periods=10).std()

    # ---- 4. Normalized MACD (Root Cause #5) ------------------------------
    #   Raw MACD histogram is in absolute index points; normalizing by a
    #   rolling price proxy eliminates scale drift over the 11-year panel.
    if "macd_hist" in out.columns:
        # Reconstruct a price proxy from cumulative returns
        price_proxy = (1.0 + ret).cumprod()
        price_proxy = price_proxy.replace(0, np.nan).ffill()
        out["macd_norm"] = out["macd_hist"] / (price_proxy + 1e-9) * 100.0
    else:
        # If MACD is missing (e.g., TBills), compute a simple MACD from returns
        ema_fast = ret.ewm(span=12, min_periods=8).mean()
        ema_slow = ret.ewm(span=26, min_periods=18).mean()
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=9, min_periods=5).mean()
        out["macd_norm"] = (macd_line - signal_line) * 100.0

    # ---- 5. Mean-reversion z-score (Root Cause #2) -----------------------
    #   Z-score of the latest return relative to a rolling window captures
    #   overextension that tends to revert, especially in EM equities.
    for win in [21, 63]:
        mu = ret.rolling(win, min_periods=max(win // 2, 10)).mean()
        sigma = ret.rolling(win, min_periods=max(win // 2, 10)).std()
        out[f"zscore_{win}d"] = (ret - mu) / (sigma + 1e-9)

    # ---- 6. RSI derivative (rate of change of RSI) -----------------------
    if "rsi" in out.columns:
        out["rsi_change_5d"] = out["rsi"].diff(5)
        out["rsi_extreme"] = ((out["rsi"] > 70) | (out["rsi"] < 30)).astype(float)

    # ---- 7. Bollinger Band derivative ------------------------------------
    if "bb_pb" in out.columns:
        out["bb_pb_change_5d"] = out["bb_pb"].diff(5)

    # ---- 8. Calendar features (Root Cause #12) ---------------------------
    if isinstance(out.index, pd.DatetimeIndex):
        out["month"] = out.index.month
        out["day_of_week"] = out.index.dayofweek
        # January effect proxy
        out["is_january"] = (out.index.month == 1).astype(float)
        # Quarter-end effect (rebalancing flows)
        out["is_quarter_end_month"] = out.index.month.isin([3, 6, 9, 12]).astype(float)

    # ---- 9. Drawdown feature ---------------------------------------------
    cum = (1.0 + ret).cumprod()
    running_max = cum.cummax()
    out["drawdown"] = cum / running_max - 1.0

    # ---- 10. Return distribution features --------------------------------
    out["return_skew_21d"] = ret.rolling(21, min_periods=10).skew()
    out["return_kurt_21d"] = ret.rolling(21, min_periods=10).kurt()

    return out


# ---------------------------------------------------------------------------
# Cross-asset feature enrichment (requires all assets loaded)
# ---------------------------------------------------------------------------

def enrich_cross_asset(
    features: Dict[str, pd.DataFrame],
    fx_returns: pd.Series | None = None,
    cpi_yoy: pd.Series | None = None,
    tbill_yield: pd.Series | None = None,
) -> Dict[str, pd.DataFrame]:
    """Add cross-asset and macro features to each asset's DataFrame.

    These features capture Egypt-specific dynamics (Root Cause #12):
    - Gold/EGX30 return spread (flight-to-safety indicator)
    - TBill carry vs equity momentum (rotation signal)
    - USD/EGP rate change momentum (devaluation pressure)
    - Inflation momentum (CPI YoY change)
    - Real yield level (TBill yield - CPI YoY)

    Parameters
    ----------
    features
        Per-asset DataFrames (already enriched by ``enrich_single_asset``).
    fx_returns
        Daily USD/EGP return series.
    cpi_yoy
        Daily YoY CPI inflation series.
    tbill_yield
        Daily annualized T-Bill yield series.
    """
    result = {k: v.copy() for k, v in features.items()}

    # --- Gold/EGX30 return spread (flight-to-safety proxy) ----------------
    egx30_ret = features.get("EGX30", pd.DataFrame()).get("return")
    gold_ret = features.get("Gold", pd.DataFrame()).get("return")

    if egx30_ret is not None and gold_ret is not None:
        # Align on shared dates and compute rolling spread
        aligned = pd.DataFrame({"egx": egx30_ret, "gold": gold_ret}).dropna()
        spread_5d = aligned["gold"].rolling(5).mean() - aligned["egx"].rolling(5).mean()
        spread_21d = aligned["gold"].rolling(21).mean() - aligned["egx"].rolling(21).mean()

        for asset, df in result.items():
            result[asset]["gold_egx_spread_5d"] = spread_5d.reindex(df.index)
            result[asset]["gold_egx_spread_21d"] = spread_21d.reindex(df.index)

    # --- TBill carry differential (cross-asset rotation) ------------------
    if tbill_yield is not None:
        # Annualized carry from T-Bills expressed as daily carry rate
        tbill_daily_carry = (1.0 + tbill_yield) ** (1.0 / 252) - 1.0
        for asset, df in result.items():
            carry = tbill_daily_carry.reindex(df.index)
            result[asset]["tbill_carry_daily"] = carry
            if "return" in df.columns:
                # Excess return over risk-free
                result[asset]["excess_over_rf_5d"] = (
                    df["return"].rolling(5).mean() - carry.rolling(5).mean()
                )

    # --- USD/EGP features (devaluation pressure, Root Cause #12) ----------
    if fx_returns is not None:
        fx_mom_5d = fx_returns.rolling(5, min_periods=3).mean()
        fx_mom_21d = fx_returns.rolling(21, min_periods=10).mean()
        fx_vol_10d = fx_returns.rolling(10, min_periods=5).std()

        for asset, df in result.items():
            result[asset]["fx_mom_5d"] = fx_mom_5d.reindex(df.index)
            result[asset]["fx_mom_21d"] = fx_mom_21d.reindex(df.index)
            result[asset]["fx_vol_10d"] = fx_vol_10d.reindex(df.index)

    # --- Inflation features (Root Cause #12) ------------------------------
    if cpi_yoy is not None:
        cpi_change_21d = cpi_yoy.diff(21)  # inflation momentum
        for asset, df in result.items():
            result[asset]["cpi_yoy"] = cpi_yoy.reindex(df.index)
            result[asset]["cpi_mom_21d"] = cpi_change_21d.reindex(df.index)

    # --- Real yield (Root Cause #12) --------------------------------------
    if tbill_yield is not None and cpi_yoy is not None:
        real_yield = tbill_yield - cpi_yoy
        for asset, df in result.items():
            result[asset]["real_yield"] = real_yield.reindex(df.index)

    # --- EGX100-relative momentum (domestic benchmark rotation signal) -----
    # Captures whether each asset is outperforming or underperforming the
    # main domestic equity benchmark — a strong predictor of rotation flows.
    egx100_ret = features.get("EGX100", pd.DataFrame()).get("return")
    if egx100_ret is not None:
        egx100_mom_5d = egx100_ret.rolling(5, min_periods=3).mean()
        egx100_mom_21d = egx100_ret.rolling(21, min_periods=10).mean()
        for asset, df in result.items():
            if "return" in df.columns:
                asset_mom_5d = df["return"].rolling(5, min_periods=3).mean()
                asset_mom_21d = df["return"].rolling(21, min_periods=10).mean()
                result[asset]["egx100_rel_mom_5d"] = (
                    asset_mom_5d - egx100_mom_5d.reindex(df.index)
                )
                result[asset]["egx100_rel_mom_21d"] = (
                    asset_mom_21d - egx100_mom_21d.reindex(df.index)
                )

    return result
