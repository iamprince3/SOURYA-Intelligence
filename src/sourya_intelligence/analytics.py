"""Pure quantitative analytics used by the research interface."""

from __future__ import annotations

import numpy as np
import pandas as pd


def calculate_sma(close: pd.Series, window: int = 20) -> pd.Series:
    """Return a simple moving average."""
    if window < 1:
        raise ValueError("window must be at least 1")
    return close.astype(float).rolling(window=window, min_periods=window).mean()


def calculate_ema(close: pd.Series, span: int = 20) -> pd.Series:
    """Return an exponentially weighted moving average."""
    if span < 1:
        raise ValueError("span must be at least 1")
    return close.astype(float).ewm(span=span, adjust=False, min_periods=span).mean()


def calculate_daily_returns(close: pd.Series) -> pd.Series:
    """Return daily percentage changes without forward filling gaps."""
    return close.astype(float).pct_change(fill_method=None)


def calculate_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Return Wilder-style relative strength index values."""
    if period < 1:
        raise ValueError("period must be at least 1")
    delta = close.astype(float).diff()
    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)
    avg_gain = gains.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = losses.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    rsi = rsi.mask((avg_loss == 0) & (avg_gain > 0), 100.0)
    rsi = rsi.mask((avg_gain == 0) & (avg_loss > 0), 0.0)
    return rsi.mask((avg_gain == 0) & (avg_loss == 0), 50.0)


def calculate_annualized_volatility(
    close: pd.Series, window: int = 20, periods_per_year: int = 252
) -> pd.Series:
    """Return rolling annualized standard deviation of daily returns."""
    if window < 2 or periods_per_year < 1:
        raise ValueError("window must be at least 2 and periods_per_year positive")
    return calculate_daily_returns(close).rolling(window=window).std() * np.sqrt(periods_per_year)


def calculate_drawdown(close: pd.Series) -> pd.Series:
    """Return drawdown from the running price peak."""
    prices = close.astype(float)
    return prices / prices.cummax() - 1.0


def build_indicators(history: pd.DataFrame) -> pd.DataFrame:
    """Add standard indicators to validated OHLCV history."""
    if history.empty or "Close" not in history:
        raise ValueError("History must contain at least one Close price")
    result = history.copy()
    close = pd.to_numeric(result["Close"], errors="raise")
    if close.isna().any() or (close <= 0).any():
        raise ValueError("Close prices must be present and positive")
    result["SMA_20"] = calculate_sma(close)
    result["SMA_50"] = calculate_sma(close, 50)
    result["EMA_20"] = calculate_ema(close)
    result["RSI_14"] = calculate_rsi(close)
    result["Daily_Return"] = calculate_daily_returns(close)
    result["Volatility_20"] = calculate_annualized_volatility(close)
    result["Drawdown"] = calculate_drawdown(close)
    return result
