"""AI research engine — bridges market data, signals, and the LLM.

Takes structured data from the analytics and signal engines, formats it
into a clear context block, and asks the LLM to produce a grounded analysis.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import pandas as pd

from .llm_service import LLMResponse, create_llm_provider
from .signals import SignalReport, generate_signal_report


@dataclass(frozen=True)
class AIResearchReport:
    """Complete AI-generated research report with provenance."""

    symbol: str
    query: str
    signal_report: SignalReport
    llm_response: LLMResponse
    data_context_summary: str


def _build_context(symbol: str, history: pd.DataFrame, signal_report: SignalReport) -> str:
    """Create a structured text context block for the LLM."""
    lines = [
        f"## Structured Market Data for {symbol}",
        f"Data range: {signal_report.data_range}",
        f"Total daily bars: {signal_report.bar_count}",
        "",
    ]

    if not history.empty:
        latest = history.iloc[-1]
        lines.append("### Latest Bar (verified market data)")
        for col in ("Open", "High", "Low", "Close", "Volume"):
            if col in history:
                val = latest[col]
                lines.append(f"- {col}: {val:,.2f}" if col != "Volume" else f"- {col}: {val:,.0f}")
        lines.append(f"- Date: {history.index[-1].date()}")
        lines.append("")

        # Price changes
        if len(history) > 1:
            prev = history["Close"].iloc[-2]
            curr = history["Close"].iloc[-1]
            change = curr - prev
            pct = (change / prev) * 100 if prev > 0 else 0
            lines.append(f"### Price Change (calculated)")
            lines.append(f"- 1-day change: {change:+,.2f} ({pct:+.2f}%)")

            if len(history) >= 5:
                w = history["Close"].iloc[-5]
                lines.append(f"- 5-day change: {curr - w:+,.2f} ({(curr - w) / w * 100:+.2f}%)")
            if len(history) >= 20:
                m = history["Close"].iloc[-20]
                lines.append(f"- 20-day change: {curr - m:+,.2f} ({(curr - m) / m * 100:+.2f}%)")
            lines.append("")

    lines.append("### Technical Signals (calculated from historical data)")
    for sig in signal_report.signals:
        lines.append(f"- **{sig.indicator}**: {sig.value} → {sig.direction}")
        lines.append(f"  {sig.explanation}")
        lines.append(f"  ⚠ Limitation: {sig.limitations}")
    lines.append("")
    lines.append(f"### Overall Signal: {signal_report.overall_direction}")
    lines.append(signal_report.overall_explanation)
    lines.append("")
    lines.append(f"### Confidence Note")
    lines.append(signal_report.confidence_note)
    lines.append("")
    lines.append("### Unavailable Information")
    lines.append("- Real-time intraday price (data may be delayed)")
    lines.append("- Fundamental data (earnings, revenue, etc.)")
    lines.append("- News sentiment analysis")
    lines.append("- Institutional ownership data")

    return "\n".join(lines)


def generate_ai_research(
    symbol: str,
    history: pd.DataFrame,
    query: str = "",
) -> AIResearchReport:
    """Generate an AI-powered research report grounded in actual market data."""
    signal_report = generate_signal_report(symbol, history)
    context = _build_context(symbol, history, signal_report)

    if not query:
        query = f"Provide a comprehensive analysis of {symbol} based on the data above."

    provider = create_llm_provider()
    llm_response = provider.generate(query, context)

    return AIResearchReport(
        symbol=symbol,
        query=query,
        signal_report=signal_report,
        llm_response=llm_response,
        data_context_summary=context,
    )
