"""Yahoo Finance data adapter with defensive OHLCV validation."""

from __future__ import annotations

import pandas as pd
import yfinance as yf

REQUIRED_COLUMNS = ("Open", "High", "Low", "Close", "Volume")


class MarketDataError(RuntimeError):
    """Raised when the external market-data provider cannot supply valid data."""


def fetch_history(symbol: str, period: str = "1y", interval: str = "1d") -> pd.DataFrame:
    """Download daily OHLCV data from yfinance and validate the response."""
    normalized = symbol.strip().upper()
    if not normalized:
        raise MarketDataError("Ticker symbol cannot be empty.")
    try:
        frame = yf.Ticker(normalized).history(
            period=period,
            interval=interval,
            auto_adjust=True,
            actions=False,
            raise_errors=True,
        )
    except Exception as exc:
        raise MarketDataError(f"Download failed for {normalized}: {exc}") from exc
    if frame is None or frame.empty:
        raise MarketDataError(f"No historical data returned for {normalized}.")
    missing = set(REQUIRED_COLUMNS) - set(frame.columns)
    if missing:
        raise MarketDataError(f"Provider response is missing: {sorted(missing)}")
    result = frame.loc[:, REQUIRED_COLUMNS].copy()
    result.index = pd.to_datetime(result.index, errors="coerce")
    result = result.loc[~result.index.isna()]
    result = result.loc[~result.index.duplicated(keep="last")].sort_index()
    for column in REQUIRED_COLUMNS:
        result[column] = pd.to_numeric(result[column], errors="coerce")
    result = result.dropna(subset=list(REQUIRED_COLUMNS))
    if result.empty or (result[["Open", "High", "Low", "Close"]] <= 0).any().any():
        raise MarketDataError("Provider returned invalid price data.")
    if (result["High"] < result["Low"]).any() or (result["Volume"] < 0).any():
        raise MarketDataError("Provider returned inconsistent OHLCV data.")
    result.index.name = "Date"
    return result
