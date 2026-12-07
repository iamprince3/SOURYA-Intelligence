"""Extended quantitative analytics — MACD, Bollinger Bands, ATR, VWAP,
Sharpe, Beta, Correlation, log returns, volume analysis, and trend detection.

All functions are pure: they accept pandas Series / DataFrames and return
Series.  No side-effects, no network calls, no database access.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# MACD
# ---------------------------------------------------------------------------
class MACDResult(NamedTuple):
    macd_line: pd.Series
    signal_line: pd.Series
    histogram: pd.Series


def calculate_macd(
    close: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> MACDResult:
    """Return MACD line, signal line, and histogram."""
    if fast < 1 or slow < 1 or signal < 1:
        raise ValueError("MACD periods must be >= 1")
    if fast >= slow:
        raise ValueError("fast period must be less than slow period")
    prices = close.astype(float)
    ema_fast = prices.ewm(span=fast, adjust=False, min_periods=fast).mean()
    ema_slow = prices.ewm(span=slow, adjust=False, min_periods=slow).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    return MACDResult(macd_line, signal_line, macd_line - signal_line)


# ---------------------------------------------------------------------------
# Bollinger Bands
# ---------------------------------------------------------------------------
class BollingerResult(NamedTuple):
    upper: pd.Series
    middle: pd.Series
    lower: pd.Series
    bandwidth: pd.Series
    percent_b: pd.Series


def calculate_bollinger_bands(
    close: pd.Series,
    window: int = 20,
    num_std: float = 2.0,
) -> BollingerResult:
    """Return Bollinger Bands (upper, middle, lower, bandwidth, %B)."""
    if window < 2:
        raise ValueError("window must be >= 2")
    if num_std <= 0:
        raise ValueError("num_std must be positive")
    prices = close.astype(float)
    middle = prices.rolling(window=window, min_periods=window).mean()
    rolling_std = prices.rolling(window=window, min_periods=window).std()
    upper = middle + num_std * rolling_std
    lower = middle - num_std * rolling_std
    bandwidth = (upper - lower) / middle
    band_range = upper - lower
    percent_b = (prices - lower) / band_range.replace(0, np.nan)
    return BollingerResult(upper, middle, lower, bandwidth, percent_b)


# ---------------------------------------------------------------------------
# ATR — Average True Range
# ---------------------------------------------------------------------------
def calculate_atr(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 14,
) -> pd.Series:
    """Return Wilder-smoothed Average True Range."""
    if period < 1:
        raise ValueError("period must be >= 1")
    h, l, c = high.astype(float), low.astype(float), close.astype(float)
    prev_close = c.shift(1)
    true_range = pd.concat(
        [h - l, (h - prev_close).abs(), (l - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return true_range.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()


# ---------------------------------------------------------------------------
# VWAP — Volume Weighted Average Price (cumulative intraday or daily)
# ---------------------------------------------------------------------------
def calculate_vwap(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series,
) -> pd.Series:
    """Return cumulative VWAP.  Meaningful only within a single session."""
    typical_price = (high.astype(float) + low.astype(float) + close.astype(float)) / 3.0
    cum_tp_vol = (typical_price * volume.astype(float)).cumsum()
    cum_vol = volume.astype(float).cumsum().replace(0, np.nan)
    return cum_tp_vol / cum_vol


# ---------------------------------------------------------------------------
# Returns
# ---------------------------------------------------------------------------
def calculate_log_returns(close: pd.Series) -> pd.Series:
    """Return log(P_t / P_{t-1})."""
    prices = close.astype(float)
    return np.log(prices / prices.shift(1))


# ---------------------------------------------------------------------------
# Risk metrics
# ---------------------------------------------------------------------------
def calculate_sharpe_ratio(
    close: pd.Series,
    risk_free_annual: float = 0.05,
    periods_per_year: int = 252,
) -> float:
    """Return annualized Sharpe ratio from daily close prices.

    Returns ``nan`` if there are fewer than 2 returns or zero volatility.
    """
    from .analytics import calculate_daily_returns

    returns = calculate_daily_returns(close).dropna()
    if len(returns) < 2:
        return float("nan")
    daily_rf = (1 + risk_free_annual) ** (1 / periods_per_year) - 1
    excess = returns - daily_rf
    std = excess.std()
    if std == 0 or np.isnan(std):
        return float("nan")
    return float(excess.mean() / std * np.sqrt(periods_per_year))


def calculate_beta(
    asset_close: pd.Series,
    benchmark_close: pd.Series,
) -> float:
    """Return beta of *asset* vs *benchmark* from daily returns.

    Returns ``nan`` if the series have fewer than 10 overlapping observations
    or the benchmark has zero variance.
    """
    from .analytics import calculate_daily_returns

    asset_ret = calculate_daily_returns(asset_close).dropna()
    bench_ret = calculate_daily_returns(benchmark_close).dropna()
    aligned = pd.concat([asset_ret, bench_ret], axis=1, join="inner").dropna()
    if len(aligned) < 10:
        return float("nan")
    a, b = aligned.iloc[:, 0], aligned.iloc[:, 1]
    var_b = b.var()
    if var_b == 0 or np.isnan(var_b):
        return float("nan")
    return float(a.cov(b) / var_b)


def calculate_correlation(
    series_a: pd.Series,
    series_b: pd.Series,
    window: int | None = None,
) -> pd.Series | float:
    """Return Pearson correlation.

    If *window* is ``None``, return a scalar overall correlation.
    Otherwise return a rolling correlation Series.
    """
    from .analytics import calculate_daily_returns

    a = calculate_daily_returns(series_a).dropna()
    b = calculate_daily_returns(series_b).dropna()
    aligned = pd.concat([a, b], axis=1, join="inner").dropna()
    if aligned.empty:
        return float("nan")
    if window is None:
        return float(aligned.iloc[:, 0].corr(aligned.iloc[:, 1]))
    if window < 2:
        raise ValueError("window must be >= 2")
    return aligned.iloc[:, 0].rolling(window).corr(aligned.iloc[:, 1])


def calculate_max_drawdown(close: pd.Series) -> float:
    """Return the maximum drawdown (negative value) from peak to trough."""
    prices = close.astype(float)
    drawdown = prices / prices.cummax() - 1.0
    return float(drawdown.min())


# ---------------------------------------------------------------------------
# Volume analysis
# ---------------------------------------------------------------------------
def calculate_volume_sma(volume: pd.Series, window: int = 20) -> pd.Series:
    """Return simple moving average of volume."""
    if window < 1:
        raise ValueError("window must be >= 1")
    return volume.astype(float).rolling(window=window, min_periods=window).mean()


def calculate_volume_ratio(volume: pd.Series, window: int = 20) -> pd.Series:
    """Return current volume / volume SMA — values > 1.5 often signal unusual activity."""
    avg = calculate_volume_sma(volume, window)
    return volume.astype(float) / avg.replace(0, np.nan)


def calculate_obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    """Return On-Balance Volume."""
    direction = close.astype(float).diff().apply(lambda x: 1 if x > 0 else (-1 if x < 0 else 0))
    return (direction * volume.astype(float)).cumsum()


# ---------------------------------------------------------------------------
# Trend detection
# ---------------------------------------------------------------------------
class TrendResult(NamedTuple):
    trend: str  # "UPTREND", "DOWNTREND", "SIDEWAYS"
    strength: str  # "STRONG", "MODERATE", "WEAK"
    description: str


def detect_trend(close: pd.Series, sma_short: int = 20, sma_long: int = 50) -> TrendResult:
    """Classify the current price trend using moving-average alignment.

    This is a *heuristic* — it describes past behaviour, not a prediction.
    """
    if len(close.dropna()) < sma_long + 5:
        return TrendResult("UNKNOWN", "WEAK", "Insufficient data for trend detection.")
    prices = close.astype(float)
    short_ma = prices.rolling(sma_short).mean()
    long_ma = prices.rolling(sma_long).mean()
    latest_price = float(prices.iloc[-1])
    latest_short = float(short_ma.iloc[-1])
    latest_long = float(long_ma.iloc[-1])

    if np.isnan(latest_short) or np.isnan(latest_long):
        return TrendResult("UNKNOWN", "WEAK", "Moving averages still warming up.")

    above_short = latest_price > latest_short
    above_long = latest_price > latest_long
    short_above_long = latest_short > latest_long

    # Separation as a proportion of price
    separation = abs(latest_short - latest_long) / latest_price if latest_price > 0 else 0

    if above_short and above_long and short_above_long:
        strength = "STRONG" if separation > 0.02 else "MODERATE"
        return TrendResult("UPTREND", strength,
                           f"Price above both MAs; short MA above long MA (sep {separation:.1%}).")
    if not above_short and not above_long and not short_above_long:
        strength = "STRONG" if separation > 0.02 else "MODERATE"
        return TrendResult("DOWNTREND", strength,
                           f"Price below both MAs; short MA below long MA (sep {separation:.1%}).")
    return TrendResult("SIDEWAYS", "WEAK",
                       "Moving averages and price are not aligned in a clear trend.")
