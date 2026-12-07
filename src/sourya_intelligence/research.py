"""Transparent, rule-based market research summaries; not investment advice."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class ResearchBrief:
    symbol: str
    stance: str
    confidence: str
    reasons: tuple[str, ...]
    risks: tuple[str, ...]


def create_research_brief(symbol: str, indicators: pd.DataFrame) -> ResearchBrief:
    """Apply published indicator rules to the latest available daily bar."""
    if indicators.empty or len(indicators) < 50:
        return ResearchBrief(symbol, "INSUFFICIENT_DATA", "LOW", ("Need at least 50 daily bars."), ())
    latest = indicators.iloc[-1]
    required = ("Close", "SMA_20", "SMA_50", "RSI_14", "Volatility_20", "Drawdown")
    if any(pd.isna(latest.get(column)) for column in required):
        return ResearchBrief(symbol, "INSUFFICIENT_DATA", "LOW", ("Indicators are still warming up."), ())
    reasons: list[str] = []
    risks: list[str] = []
    score = 0
    if latest["Close"] > latest["SMA_20"] > latest["SMA_50"]:
        score += 2
        reasons.append("Price is above the 20- and 50-day moving averages.")
    elif latest["Close"] < latest["SMA_20"] < latest["SMA_50"]:
        score -= 2
        reasons.append("Price is below the 20- and 50-day moving averages.")
    if latest["RSI_14"] < 30:
        score += 1
        reasons.append("RSI is below 30 (oversold condition).")
    elif latest["RSI_14"] > 70:
        score -= 1
        risks.append("RSI is above 70 (overbought condition).")
    if latest["Drawdown"] <= -0.20:
        score -= 1
        risks.append("Price is more than 20% below its running peak.")
    if latest["Volatility_20"] >= 0.45:
        risks.append("20-day annualized volatility is elevated.")
    stance = "WATCH / POSITIVE" if score >= 1 else "WATCH / NEGATIVE" if score <= -1 else "NEUTRAL"
    confidence = "MEDIUM" if len(reasons) + len(risks) >= 2 else "LOW"
    return ResearchBrief(symbol, stance, confidence, tuple(reasons) or ("Signals are mixed.",), tuple(risks))
