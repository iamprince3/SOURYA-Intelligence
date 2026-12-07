"""Technical signal engine — wraps indicator calculations into structured,
explainable signal objects with data provenance and confidence notes.

Signals are *descriptive* (they explain what indicators show), never
*prescriptive* (they don't tell the user to buy or sell).
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

from .analytics import (
    build_indicators,
    calculate_rsi,
)
from .analytics_extended import (
    MACDResult,
    calculate_atr,
    calculate_bollinger_bands,
    calculate_macd,
    calculate_max_drawdown,
    calculate_sharpe_ratio,
    calculate_volume_ratio,
    detect_trend,
)


SignalDirection = Literal["BULLISH", "BEARISH", "NEUTRAL", "UNKNOWN"]


@dataclass(frozen=True)
class TechnicalSignal:
    """A single indicator-based observation."""

    indicator: str
    value: float | str
    direction: SignalDirection
    explanation: str
    limitations: str
    data_timestamp: str  # ISO-8601 of the last bar used


@dataclass(frozen=True)
class SignalReport:
    """Aggregated signal report for a symbol."""

    symbol: str
    generated_at: str
    data_range: str
    bar_count: int
    signals: tuple[TechnicalSignal, ...]
    overall_direction: SignalDirection
    overall_explanation: str
    confidence_note: str = (
        "Signals are based on historical price heuristics. "
        "They describe past behaviour and do not predict future prices."
    )


def _ts(index: pd.DatetimeIndex) -> str:
    """ISO timestamp of the last bar."""
    return str(index[-1].date()) if len(index) > 0 else "unknown"


def generate_signal_report(
    symbol: str,
    history: pd.DataFrame,
) -> SignalReport:
    """Build a complete signal report from validated OHLCV history.

    Returns a ``SignalReport`` even when data is sparse — signals that
    cannot be computed are omitted rather than fabricated.
    """
    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    if history.empty or "Close" not in history:
        return SignalReport(
            symbol=symbol,
            generated_at=now,
            data_range="N/A",
            bar_count=0,
            signals=(),
            overall_direction="UNKNOWN",
            overall_explanation="No price data available.",
        )

    indicators = build_indicators(history)
    close = indicators["Close"].astype(float)
    ts = _ts(indicators.index)
    data_range = f"{indicators.index[0].date()} → {indicators.index[-1].date()}"
    signals: list[TechnicalSignal] = []
    latest = indicators.iloc[-1]

    # --- Moving-average alignment ---
    if not pd.isna(latest.get("SMA_20")) and not pd.isna(latest.get("SMA_50")):
        price = float(latest["Close"])
        sma20 = float(latest["SMA_20"])
        sma50 = float(latest["SMA_50"])
        if price > sma20 > sma50:
            direction: SignalDirection = "BULLISH"
            explanation = f"Price ({price:,.2f}) > SMA-20 ({sma20:,.2f}) > SMA-50 ({sma50:,.2f})."
        elif price < sma20 < sma50:
            direction = "BEARISH"
            explanation = f"Price ({price:,.2f}) < SMA-20 ({sma20:,.2f}) < SMA-50 ({sma50:,.2f})."
        else:
            direction = "NEUTRAL"
            explanation = f"MAs are not aligned. Price={price:,.2f}, SMA-20={sma20:,.2f}, SMA-50={sma50:,.2f}."
        signals.append(TechnicalSignal(
            indicator="Moving Average Alignment",
            value=f"SMA20={sma20:,.2f} SMA50={sma50:,.2f}",
            direction=direction,
            explanation=explanation,
            limitations="Moving averages lag price action.",
            data_timestamp=ts,
        ))

    # --- RSI ---
    rsi_val = latest.get("RSI_14")
    if rsi_val is not None and not pd.isna(rsi_val):
        rsi_f = float(rsi_val)
        if rsi_f < 30:
            direction = "BULLISH"
            explanation = f"RSI-14 at {rsi_f:.1f} — oversold territory."
        elif rsi_f > 70:
            direction = "BEARISH"
            explanation = f"RSI-14 at {rsi_f:.1f} — overbought territory."
        else:
            direction = "NEUTRAL"
            explanation = f"RSI-14 at {rsi_f:.1f} — within normal range."
        signals.append(TechnicalSignal(
            indicator="RSI (14)",
            value=round(rsi_f, 2),
            direction=direction,
            explanation=explanation,
            limitations="RSI can stay overbought/oversold in strong trends.",
            data_timestamp=ts,
        ))

    # --- MACD ---
    if len(close) >= 35:
        try:
            macd = calculate_macd(close)
            macd_val = float(macd.macd_line.iloc[-1])
            sig_val = float(macd.signal_line.iloc[-1])
            hist_val = float(macd.histogram.iloc[-1])
            if not (np.isnan(macd_val) or np.isnan(sig_val)):
                if hist_val > 0:
                    direction = "BULLISH"
                    explanation = f"MACD ({macd_val:,.4f}) above signal ({sig_val:,.4f}); histogram positive."
                elif hist_val < 0:
                    direction = "BEARISH"
                    explanation = f"MACD ({macd_val:,.4f}) below signal ({sig_val:,.4f}); histogram negative."
                else:
                    direction = "NEUTRAL"
                    explanation = "MACD and signal are converging."
                signals.append(TechnicalSignal(
                    indicator="MACD (12,26,9)",
                    value=round(macd_val, 4),
                    direction=direction,
                    explanation=explanation,
                    limitations="MACD is a lagging indicator derived from EMAs.",
                    data_timestamp=ts,
                ))
        except (ValueError, ZeroDivisionError):
            pass

    # --- Bollinger Bands ---
    if len(close) >= 20:
        try:
            bb = calculate_bollinger_bands(close)
            pctb = float(bb.percent_b.iloc[-1])
            bw = float(bb.bandwidth.iloc[-1])
            if not np.isnan(pctb):
                if pctb > 1.0:
                    direction = "BEARISH"
                    explanation = f"%B={pctb:.2f} — price above upper band (potential overextension)."
                elif pctb < 0.0:
                    direction = "BULLISH"
                    explanation = f"%B={pctb:.2f} — price below lower band (potential bounce)."
                else:
                    direction = "NEUTRAL"
                    explanation = f"%B={pctb:.2f} — price within bands."
                signals.append(TechnicalSignal(
                    indicator="Bollinger Bands (20,2)",
                    value=round(pctb, 3),
                    direction=direction,
                    explanation=explanation,
                    limitations="Bollinger Bands assume normally distributed returns.",
                    data_timestamp=ts,
                ))
        except (ValueError, ZeroDivisionError):
            pass

    # --- ATR ---
    if "High" in history and "Low" in history and len(close) >= 14:
        try:
            atr = calculate_atr(indicators["High"], indicators["Low"], close)
            atr_val = float(atr.iloc[-1])
            if not np.isnan(atr_val):
                atr_pct = atr_val / float(close.iloc[-1]) * 100
                signals.append(TechnicalSignal(
                    indicator="ATR (14)",
                    value=round(atr_val, 2),
                    direction="NEUTRAL",
                    explanation=f"ATR={atr_val:,.2f} ({atr_pct:.1f}% of price). Higher = more volatile.",
                    limitations="ATR measures volatility magnitude, not direction.",
                    data_timestamp=ts,
                ))
        except (ValueError, ZeroDivisionError):
            pass

    # --- Volume ratio ---
    if "Volume" in history and len(close) >= 20:
        try:
            vratio = calculate_volume_ratio(indicators["Volume"])
            vr_val = float(vratio.iloc[-1])
            if not np.isnan(vr_val):
                if vr_val > 1.5:
                    explanation = f"Volume ratio {vr_val:.2f}× — unusually high activity."
                elif vr_val < 0.5:
                    explanation = f"Volume ratio {vr_val:.2f}× — unusually low activity."
                else:
                    explanation = f"Volume ratio {vr_val:.2f}× — within normal range."
                signals.append(TechnicalSignal(
                    indicator="Volume Ratio (20)",
                    value=round(vr_val, 2),
                    direction="NEUTRAL",
                    explanation=explanation,
                    limitations="Volume alone does not indicate direction.",
                    data_timestamp=ts,
                ))
        except (ValueError, ZeroDivisionError):
            pass

    # --- Trend ---
    trend = detect_trend(close)
    if trend.trend != "UNKNOWN":
        td: SignalDirection = (
            "BULLISH" if trend.trend == "UPTREND"
            else "BEARISH" if trend.trend == "DOWNTREND"
            else "NEUTRAL"
        )
        signals.append(TechnicalSignal(
            indicator="Trend (MA alignment)",
            value=f"{trend.trend} ({trend.strength})",
            direction=td,
            explanation=trend.description,
            limitations="Trend classification is based on past price behaviour.",
            data_timestamp=ts,
        ))

    # --- Drawdown ---
    dd_val = latest.get("Drawdown")
    if dd_val is not None and not pd.isna(dd_val):
        dd_f = float(dd_val)
        if dd_f <= -0.20:
            direction = "BEARISH"
            explanation = f"Current drawdown {dd_f:.1%} from running peak — significant decline."
        elif dd_f <= -0.10:
            direction = "NEUTRAL"
            explanation = f"Current drawdown {dd_f:.1%} from running peak."
        else:
            direction = "NEUTRAL"
            explanation = f"Current drawdown {dd_f:.1%} — near recent highs."
        signals.append(TechnicalSignal(
            indicator="Drawdown",
            value=round(dd_f * 100, 1),
            direction=direction,
            explanation=explanation,
            limitations="Drawdown measures decline from peak, not recovery probability.",
            data_timestamp=ts,
        ))

    # --- Aggregate ---
    bullish = sum(1 for s in signals if s.direction == "BULLISH")
    bearish = sum(1 for s in signals if s.direction == "BEARISH")
    if bullish > bearish and bullish >= 3:
        overall: SignalDirection = "BULLISH"
        overall_text = f"{bullish} of {len(signals)} signals lean bullish."
    elif bearish > bullish and bearish >= 3:
        overall = "BEARISH"
        overall_text = f"{bearish} of {len(signals)} signals lean bearish."
    else:
        overall = "NEUTRAL"
        overall_text = f"Mixed signals: {bullish} bullish, {bearish} bearish, {len(signals) - bullish - bearish} neutral."

    return SignalReport(
        symbol=symbol,
        generated_at=now,
        data_range=data_range,
        bar_count=len(history),
        signals=tuple(signals),
        overall_direction=overall,
        overall_explanation=overall_text,
    )
