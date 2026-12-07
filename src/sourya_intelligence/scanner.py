"""Stock scanner / screener — finds stocks matching technical criteria.

Scans a configurable watchlist of tickers, loads cached data, and
filters based on user-defined conditions.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .analytics import build_indicators
from .analytics_extended import (
    calculate_atr,
    calculate_bollinger_bands,
    calculate_macd,
    calculate_volume_ratio,
    detect_trend,
)
from .database import load_history


# --- Default watchlists ---

INDIA_WATCHLIST = [
    "RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS", "ICICIBANK.NS",
    "HINDUNILVR.NS", "ITC.NS", "SBIN.NS", "BAJFINANCE.NS", "BHARTIARTL.NS",
    "KOTAKBANK.NS", "LT.NS", "HCLTECH.NS", "WIPRO.NS", "AXISBANK.NS",
    "ASIANPAINT.NS", "MARUTI.NS", "TITAN.NS", "SUNPHARMA.NS", "ULTRACEMCO.NS",
]

US_WATCHLIST = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA",
    "META", "TSLA", "BRK-B", "JPM", "V",
]

CRYPTO_WATCHLIST = [
    "BTC-USD", "ETH-USD", "BNB-USD", "SOL-USD", "XRP-USD",
]

INDEX_WATCHLIST = [
    "^NSEI", "^BSESN", "^NSEBANK",
]


@dataclass(frozen=True)
class ScanResult:
    """A single stock's scan result."""

    symbol: str
    close: float
    change_1d_pct: float
    rsi_14: float | None
    trend: str
    trend_strength: str
    volume_ratio: float | None
    macd_direction: str
    bb_position: str
    atr_pct: float | None
    data_bars: int
    last_date: str
    alerts: tuple[str, ...] = ()


@dataclass(frozen=True)
class ScanReport:
    """Aggregated scanner output."""

    results: tuple[ScanResult, ...]
    scanned: int
    skipped: int
    filter_used: str


def _safe_float(val: object) -> float | None:
    """Convert to float or return None if NaN/missing."""
    try:
        f = float(val)  # type: ignore[arg-type]
        return None if np.isnan(f) else f
    except (TypeError, ValueError):
        return None


def scan_single(symbol: str) -> ScanResult | None:
    """Scan a single ticker using locally cached data."""
    try:
        history = load_history(symbol)
    except (ValueError, OSError):
        return None
    if history.empty or len(history) < 20:
        return None

    try:
        ind = build_indicators(history)
    except (ValueError, ZeroDivisionError):
        return None

    latest = ind.iloc[-1]
    close = float(latest["Close"])
    prev = float(ind["Close"].iloc[-2]) if len(ind) > 1 else close
    change = ((close - prev) / prev * 100) if prev > 0 else 0.0

    # RSI
    rsi = _safe_float(latest.get("RSI_14"))

    # Trend
    trend_result = detect_trend(ind["Close"].astype(float))

    # Volume ratio
    vratio: float | None = None
    if "Volume" in ind and len(ind) >= 20:
        try:
            vr = calculate_volume_ratio(ind["Volume"])
            vratio = _safe_float(vr.iloc[-1])
        except (ValueError, ZeroDivisionError):
            pass

    # MACD
    macd_dir = "N/A"
    if len(ind) >= 35:
        try:
            macd = calculate_macd(ind["Close"].astype(float))
            hist = float(macd.histogram.iloc[-1])
            if not np.isnan(hist):
                macd_dir = "BULLISH" if hist > 0 else "BEARISH" if hist < 0 else "NEUTRAL"
        except (ValueError, ZeroDivisionError):
            pass

    # Bollinger %B
    bb_pos = "N/A"
    if len(ind) >= 20:
        try:
            bb = calculate_bollinger_bands(ind["Close"].astype(float))
            pctb = float(bb.percent_b.iloc[-1])
            if not np.isnan(pctb):
                if pctb > 1.0:
                    bb_pos = "ABOVE"
                elif pctb < 0.0:
                    bb_pos = "BELOW"
                else:
                    bb_pos = f"{pctb:.0%}"
        except (ValueError, ZeroDivisionError):
            pass

    # ATR
    atr_pct: float | None = None
    if "High" in ind and "Low" in ind and len(ind) >= 14:
        try:
            atr = calculate_atr(ind["High"], ind["Low"], ind["Close"])
            atr_val = float(atr.iloc[-1])
            if not np.isnan(atr_val) and close > 0:
                atr_pct = atr_val / close * 100
        except (ValueError, ZeroDivisionError):
            pass

    # Alerts
    alerts: list[str] = []
    if rsi is not None and rsi < 30:
        alerts.append("RSI oversold")
    if rsi is not None and rsi > 70:
        alerts.append("RSI overbought")
    if vratio is not None and vratio > 2.0:
        alerts.append("Unusual volume")
    if macd_dir == "BULLISH" and trend_result.trend == "UPTREND":
        alerts.append("Bullish confluence")
    if macd_dir == "BEARISH" and trend_result.trend == "DOWNTREND":
        alerts.append("Bearish confluence")
    if bb_pos == "BELOW":
        alerts.append("Below Bollinger lower band")
    if bb_pos == "ABOVE":
        alerts.append("Above Bollinger upper band")

    return ScanResult(
        symbol=symbol,
        close=close,
        change_1d_pct=round(change, 2),
        rsi_14=round(rsi, 1) if rsi is not None else None,
        trend=trend_result.trend,
        trend_strength=trend_result.strength,
        volume_ratio=round(vratio, 2) if vratio is not None else None,
        macd_direction=macd_dir,
        bb_position=bb_pos,
        atr_pct=round(atr_pct, 2) if atr_pct is not None else None,
        data_bars=len(history),
        last_date=str(ind.index[-1].date()),
        alerts=tuple(alerts),
    )


def run_scan(
    watchlist: list[str] | None = None,
    filter_rsi_below: float | None = None,
    filter_rsi_above: float | None = None,
    filter_trend: str | None = None,
    filter_unusual_volume: bool = False,
) -> ScanReport:
    """Scan a watchlist and optionally filter results."""
    if watchlist is None:
        watchlist = INDIA_WATCHLIST

    results: list[ScanResult] = []
    skipped = 0

    for sym in watchlist:
        result = scan_single(sym)
        if result is None:
            skipped += 1
            continue

        # Apply filters
        if filter_rsi_below is not None and (result.rsi_14 is None or result.rsi_14 >= filter_rsi_below):
            continue
        if filter_rsi_above is not None and (result.rsi_14 is None or result.rsi_14 <= filter_rsi_above):
            continue
        if filter_trend is not None and result.trend != filter_trend.upper():
            continue
        if filter_unusual_volume and (result.volume_ratio is None or result.volume_ratio < 1.5):
            continue

        results.append(result)

    filter_desc = "All stocks"
    if filter_rsi_below:
        filter_desc = f"RSI < {filter_rsi_below}"
    elif filter_rsi_above:
        filter_desc = f"RSI > {filter_rsi_above}"
    elif filter_trend:
        filter_desc = f"Trend = {filter_trend}"
    elif filter_unusual_volume:
        filter_desc = "Unusual volume (> 1.5×)"

    return ScanReport(
        results=tuple(results),
        scanned=len(watchlist),
        skipped=skipped,
        filter_used=filter_desc,
    )
