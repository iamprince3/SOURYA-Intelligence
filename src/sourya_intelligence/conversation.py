"""Conversation manager for the SOURYA voice / text assistant.

Maintains a conversation history and routes user queries to the
appropriate data + analysis pipeline.
"""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass, field

from .ai_research import generate_ai_research
from .database import load_history, save_history
from .llm_service import LLMResponse, create_llm_provider
from .market_data import MarketDataError, fetch_history
from .paper_trading import (
    RiskError,
    list_trades,
    portfolio_snapshot,
    record_trade,
)
from .prediction_market import fetch_active_markets
from .signals import generate_signal_report


@dataclass
class Message:
    role: str  # "user" or "assistant"
    content: str
    timestamp: str = field(default_factory=lambda: dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))


@dataclass
class ConversationState:
    """In-memory conversation state (persists for the session)."""

    messages: list[Message] = field(default_factory=list)
    current_symbol: str = ""
    language: str = "English"

    def add_user(self, text: str) -> None:
        self.messages.append(Message(role="user", content=text))

    def add_assistant(self, text: str) -> None:
        self.messages.append(Message(role="assistant", content=text))


# --- Intent detection (simple keyword-based) ---

_TICKER_PATTERNS = [
    r"\b([A-Z]{2,10}(?:\.[A-Z]{1,3})?)\b",  # RELIANCE.NS, AAPL, TCS.NS
]

_ANALYSIS_KEYWORDS = {"analyze", "analyse", "analysis", "technical", "signals", "trend", "rsi", "macd"}
_PREDICTION_KEYWORDS = {"prediction", "polymarket", "prediction market", "event", "probability"}
_PORTFOLIO_KEYWORDS = {"portfolio", "position", "balance", "cash", "paper", "trade", "buy", "sell"}
_HINDI_ANALYSIS = {"विश्लेषण", "बताओ", "क्या है", "कैसा", "trend", "analysis"}


def _detect_intent(text: str) -> str:
    """Simple keyword-based intent classification."""
    lower = text.lower()
    if any(kw in lower for kw in _PREDICTION_KEYWORDS):
        return "prediction_markets"
    if any(kw in lower for kw in _PORTFOLIO_KEYWORDS):
        return "portfolio"
    if any(kw in lower for kw in _ANALYSIS_KEYWORDS) or any(kw in text for kw in _HINDI_ANALYSIS):
        return "analyze_stock"
    # Default: try to find a ticker and analyze it
    for pattern in _TICKER_PATTERNS:
        if re.search(pattern, text):
            return "analyze_stock"
    return "general_question"


def _extract_ticker(text: str, fallback: str = "") -> str:
    """Extract ticker symbol from user text."""
    # Common Indian stock name mappings
    name_map = {
        "reliance": "RELIANCE.NS",
        "tcs": "TCS.NS",
        "infosys": "INFY.NS",
        "infy": "INFY.NS",
        "hdfc": "HDFCBANK.NS",
        "icici": "ICICIBANK.NS",
        "wipro": "WIPRO.NS",
        "sbi": "SBIN.NS",
        "nifty": "^NSEI",
        "sensex": "^BSESN",
        "nifty 50": "^NSEI",
        "bank nifty": "^NSEBANK",
        "apple": "AAPL",
        "microsoft": "MSFT",
        "google": "GOOGL",
        "tesla": "TSLA",
        "bitcoin": "BTC-USD",
        "ethereum": "ETH-USD",
    }
    lower = text.lower()
    for name, ticker in name_map.items():
        if name in lower:
            return ticker
    # Try direct pattern match
    for pattern in _TICKER_PATTERNS:
        match = re.search(pattern, text)
        if match:
            candidate = match.group(1)
            # Filter common English words
            if candidate not in {"THE", "AND", "FOR", "NOT", "BUT", "ARE", "WAS", "HAS", "HIS", "HER",
                                 "HOW", "WHO", "WHY", "CAN", "MAY", "ALL", "ANY", "ITS", "MY", "UP",
                                 "WHAT", "THIS", "THAT", "WITH", "HAVE", "FROM", "WHICH", "ABOUT",
                                 "SHOW", "FIND", "GIVE", "TELL", "RSI", "MACD", "SMA", "EMA", "ATR",
                                 "SOURYA", "BUY", "SELL"}:
                return candidate
    return fallback


def process_message(
    user_text: str,
    state: ConversationState,
) -> str:
    """Process a user message and return the assistant's response.

    This is the main entry point for both text chat and voice input.
    """
    state.add_user(user_text)
    intent = _detect_intent(user_text)

    try:
        if intent == "prediction_markets":
            response = _handle_prediction_markets(user_text)
        elif intent == "portfolio":
            response = _handle_portfolio(user_text, state)
        elif intent == "analyze_stock":
            ticker = _extract_ticker(user_text, state.current_symbol)
            if not ticker:
                response = "I couldn't identify a stock ticker. Please specify a symbol like RELIANCE.NS, AAPL, or TCS.NS."
            else:
                state.current_symbol = ticker
                response = _handle_stock_analysis(ticker, user_text, state)
        else:
            response = _handle_general_question(user_text, state)
    except Exception as exc:
        response = f"An error occurred: {exc}"

    state.add_assistant(response)
    return response


def _handle_stock_analysis(ticker: str, query: str, state: ConversationState) -> str:
    """Fetch data if needed, run analysis, and optionally use LLM."""
    # Try to load cached data first
    try:
        history = load_history(ticker)
    except (ValueError, OSError):
        history = None

    # If no cached data or very stale, fetch
    if history is None or history.empty:
        try:
            downloaded = fetch_history(ticker, period="1y")
            save_history(ticker, downloaded)
            history = load_history(ticker)
        except (MarketDataError, ValueError, OSError) as exc:
            return f"Could not retrieve data for {ticker}: {exc}"

    if history is None or history.empty:
        return f"No data available for {ticker}."

    # Generate AI research (will use LLM if configured, fallback to signals only)
    report = generate_ai_research(ticker, history, query)

    if report.llm_response.configured:
        return report.llm_response.text
    else:
        # Fallback: present signal report as text
        sr = report.signal_report
        lines = [f"**{ticker} — Technical Analysis** (data: {sr.data_range})", ""]
        for sig in sr.signals:
            emoji = "🟢" if sig.direction == "BULLISH" else "🔴" if sig.direction == "BEARISH" else "⚪"
            lines.append(f"{emoji} **{sig.indicator}**: {sig.value}")
            lines.append(f"   {sig.explanation}")
        lines.append("")
        lines.append(f"**Overall**: {sr.overall_direction} — {sr.overall_explanation}")
        lines.append("")
        lines.append(f"⚠ {sr.confidence_note}")
        lines.append("")
        lines.append(f"_To enable AI-powered analysis, configure SOURYA_LLM_PROVIDER and SOURYA_LLM_API_KEY._")
        return "\n".join(lines)


def _handle_prediction_markets(query: str) -> str:
    """Fetch and present prediction market data."""
    result = fetch_active_markets()
    if not result.available:
        return f"Prediction market data is currently unavailable: {result.message}"

    lines = [f"**Prediction Markets** (source: {result.source})", ""]
    for market in result.markets[:5]:
        lines.append(f"• **{market.get('Question', 'N/A')}**")
        lines.append(f"  Outcomes: {market.get('Outcomes', 'N/A')}")
        lines.append(f"  Probabilities: {market.get('Probabilities', 'N/A')}")
        vol = market.get("Volume")
        lines.append(f"  Volume: {vol:,.0f}" if isinstance(vol, (int, float)) else "  Volume: N/A")
        lines.append("")
    lines.append("_These are prediction-market probabilities, not stock prices._")
    return "\n".join(lines)


def _handle_portfolio(query: str, state: ConversationState) -> str:
    """Present paper portfolio status."""
    try:
        prices = {}
        if state.current_symbol:
            history = load_history(state.current_symbol)
            if not history.empty:
                prices[state.current_symbol] = float(history["Close"].iloc[-1])
        snap = portfolio_snapshot(prices)
        lines = [
            "**Paper Portfolio** (simulation only)",
            "",
            f"- Cash: ₹{snap.cash:,.2f}",
            f"- Market Value: ₹{snap.market_value:,.2f}",
            f"- Total Equity: ₹{snap.equity:,.2f}",
            "",
        ]
        if not snap.positions.empty:
            lines.append("**Positions:**")
            for _, pos in snap.positions.iterrows():
                lines.append(
                    f"- {pos['Symbol']}: {pos['Quantity']:.2f} shares @ avg ₹{pos['Average Cost']:,.2f} "
                    f"(current: ₹{pos['Last Price']:,.2f}, value: ₹{pos['Market Value']:,.2f})"
                )
        else:
            lines.append("No open positions.")
        return "\n".join(lines)
    except Exception as exc:
        return f"Could not load portfolio: {exc}"


def _handle_general_question(query: str, state: ConversationState) -> str:
    """Route general questions to the LLM or provide a helpful fallback."""
    provider = create_llm_provider()
    context = ""
    if state.current_symbol:
        context = f"The user is currently looking at {state.current_symbol}."
    response = provider.generate(query, context)
    if response.configured:
        return response.text
    return (
        "I can help you with:\n"
        "• **Stock analysis** — \"Analyze RELIANCE.NS\" or \"TCS ka trend kya hai?\"\n"
        "• **Prediction markets** — \"Show prediction markets\"\n"
        "• **Portfolio** — \"Show my portfolio\"\n"
        "• **Technical indicators** — \"RSI of INFY.NS\"\n\n"
        "For AI-powered conversations, configure SOURYA_LLM_PROVIDER in your .env file."
    )
