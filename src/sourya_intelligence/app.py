"""SOURYA Intelligence — Multi-page Streamlit Application.

Emerald Energy theme:  Background #071A16, Accent #34D399.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import asdict

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import sys
from pathlib import Path

# Ensure package root is in sys.path for direct execution via streamlit run
_PKG_ROOT = Path(__file__).resolve().parent.parent
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

try:
    from .analytics import build_indicators
    from .analytics_extended import (
        calculate_atr,
        calculate_bollinger_bands,
        calculate_log_returns,
        calculate_macd,
        calculate_max_drawdown,
        calculate_obv,
        calculate_sharpe_ratio,
        calculate_volume_ratio,
        detect_trend,
    )
    from .conversation import ConversationState, process_message
    from .database import load_history, save_history
    from .market_data import MarketDataError, fetch_history
    from .paper_trading import RiskError, list_trades, portfolio_snapshot, record_trade
    from .prediction_market import fetch_active_markets
    from .research import create_research_brief
    from .scanner import (
        CRYPTO_WATCHLIST,
        INDIA_WATCHLIST,
        INDEX_WATCHLIST,
        US_WATCHLIST,
        run_scan,
        scan_single,
    )
    from .signals import generate_signal_report
except ImportError:
    from sourya_intelligence.analytics import build_indicators
    from sourya_intelligence.analytics_extended import (
        calculate_atr,
        calculate_bollinger_bands,
        calculate_log_returns,
        calculate_macd,
        calculate_max_drawdown,
        calculate_obv,
        calculate_sharpe_ratio,
        calculate_volume_ratio,
        detect_trend,
    )
    from sourya_intelligence.conversation import ConversationState, process_message
    from sourya_intelligence.database import load_history, save_history
    from sourya_intelligence.market_data import MarketDataError, fetch_history
    from sourya_intelligence.paper_trading import RiskError, list_trades, portfolio_snapshot, record_trade
    from sourya_intelligence.prediction_market import fetch_active_markets
    from sourya_intelligence.research import create_research_brief
    from sourya_intelligence.scanner import (
        CRYPTO_WATCHLIST,
        INDIA_WATCHLIST,
        INDEX_WATCHLIST,
        US_WATCHLIST,
        run_scan,
        scan_single,
    )
    from sourya_intelligence.signals import generate_signal_report

# ---------------------------------------------------------------------------
# Theme / styling
# ---------------------------------------------------------------------------

EMERALD_CSS = """
<style>
    /* Emerald Energy theme */
    :root {
        --bg-primary: #071A16;
        --bg-secondary: #0D2B24;
        --bg-card: #0F332B;
        --accent: #34D399;
        --accent-dim: #1a6b4d;
        --text-primary: #E2E8F0;
        --text-secondary: #94A3B8;
        --text-muted: #64748B;
        --border: #1E4D40;
        --danger: #EF4444;
        --warning: #F59E0B;
        --success: #34D399;
    }

    .stApp {
        background-color: var(--bg-primary) !important;
    }

    .main .block-container {
        padding-top: 2rem;
        max-width: 1400px;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: var(--bg-secondary) !important;
        border-right: 1px solid var(--border) !important;
    }

    section[data-testid="stSidebar"] .stMarkdown {
        color: var(--text-primary) !important;
    }

    /* Headers */
    h1, h2, h3 {
        color: var(--accent) !important;
        font-family: 'Inter', 'Segoe UI', sans-serif !important;
    }

    h1 {
        font-size: 2rem !important;
        letter-spacing: -0.02em;
    }

    /* Metric cards */
    [data-testid="stMetric"] {
        background-color: var(--bg-card) !important;
        border: 1px solid var(--border) !important;
        border-radius: 0.75rem !important;
        padding: 1rem 1.25rem !important;
    }

    [data-testid="stMetricLabel"] {
        color: var(--text-secondary) !important;
        font-size: 0.8rem !important;
        text-transform: uppercase !important;
        letter-spacing: 0.05em !important;
    }

    [data-testid="stMetricValue"] {
        color: var(--text-primary) !important;
        font-family: 'JetBrains Mono', 'Consolas', monospace !important;
    }

    /* Dataframes */
    .stDataFrame {
        border: 1px solid var(--border) !important;
        border-radius: 0.5rem !important;
    }

    /* Buttons */
    .stButton > button {
        background-color: var(--accent-dim) !important;
        color: var(--text-primary) !important;
        border: 1px solid var(--accent) !important;
        border-radius: 0.5rem !important;
        transition: all 0.2s ease !important;
    }

    .stButton > button:hover {
        background-color: var(--accent) !important;
        color: var(--bg-primary) !important;
    }

    /* Expander */
    .streamlit-expanderHeader {
        background-color: var(--bg-card) !important;
        border: 1px solid var(--border) !important;
        border-radius: 0.5rem !important;
        color: var(--text-primary) !important;
    }

    /* Chat messages */
    .stChatMessage {
        background-color: var(--bg-card) !important;
        border: 1px solid var(--border) !important;
        border-radius: 0.75rem !important;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
    }

    .stTabs [data-baseweb="tab"] {
        background-color: var(--bg-card) !important;
        border: 1px solid var(--border) !important;
        border-radius: 0.5rem 0.5rem 0 0 !important;
        color: var(--text-secondary) !important;
    }

    .stTabs [aria-selected="true"] {
        background-color: var(--accent-dim) !important;
        color: var(--accent) !important;
        border-color: var(--accent) !important;
    }

    /* Footer disclaimer */
    .disclaimer {
        text-align: center;
        color: var(--text-muted);
        font-size: 0.75rem;
        padding: 1.5rem 0;
        border-top: 1px solid var(--border);
        margin-top: 3rem;
    }

    /* Voice button */
    .voice-btn {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 56px;
        height: 56px;
        border-radius: 50%;
        background: linear-gradient(135deg, #34D399, #059669);
        border: 2px solid #34D399;
        cursor: pointer;
        transition: all 0.3s ease;
        box-shadow: 0 0 20px rgba(52, 211, 153, 0.3);
    }

    .voice-btn:hover {
        box-shadow: 0 0 30px rgba(52, 211, 153, 0.5);
        transform: scale(1.05);
    }

    /* Scrollbar */
    ::-webkit-scrollbar {
        width: 6px;
        height: 6px;
    }
    ::-webkit-scrollbar-track {
        background: var(--bg-primary);
    }
    ::-webkit-scrollbar-thumb {
        background: var(--border);
        border-radius: 3px;
    }
    ::-webkit-scrollbar-thumb:hover {
        background: var(--accent-dim);
    }
</style>
"""

# Plotly dark template matching our theme
PLOTLY_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="#071A16",
    plot_bgcolor="#0D2B24",
    font=dict(color="#E2E8F0", family="Inter, Segoe UI, sans-serif"),
    hovermode="x unified",
    margin=dict(l=20, r=20, t=35, b=20),
    xaxis=dict(gridcolor="#1E4D40", showgrid=True),
    yaxis=dict(gridcolor="#1E4D40", showgrid=True),
)


TEXT = {
    "हिंदी": {
        "title": "☀️ SOURYA Intelligence",
        "tagline": "Illuminate the Markets — बाज़ार को समझो।",
        "symbol": "टिकर सिंबल",
        "period": "इतिहास अवधि",
        "refresh": "डेटा लाएँ / अपडेट करें",
        "source": "स्रोत: Yahoo Finance via yfinance. Data में देरी या त्रुटि हो सकती है।",
        "no_data": "स्थानीय cache में data नहीं है। पहले डेटा लाएँ।",
        "disclaimer": "यह एक research tool है, निवेश सलाह या real-trading system नहीं। कोई वास्तविक पैसे का लेन-देन नहीं होता।",
    },
    "English": {
        "title": "☀️ SOURYA Intelligence",
        "tagline": "Illuminate the Markets.",
        "symbol": "Ticker Symbol",
        "period": "Historical period",
        "refresh": "Fetch / refresh data",
        "source": "Source: Yahoo Finance via yfinance. Data can be delayed or unavailable.",
        "no_data": "No data is stored locally yet. Fetch data first.",
        "disclaimer": "This is a research tool, not investment advice or a real-trading system. No real money is involved.",
    },
}


# ---------------------------------------------------------------------------
# Plotly chart helpers
# ---------------------------------------------------------------------------

def _candlestick_chart(df: pd.DataFrame, symbol: str) -> go.Figure:
    """Professional candlestick chart with volume bars."""
    from plotly.subplots import make_subplots
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.03,
                        row_heights=[0.75, 0.25])

    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"],
        low=df["Low"], close=df["Close"], name=symbol,
        increasing_line_color="#34D399", decreasing_line_color="#EF4444",
    ), row=1, col=1)

    if "SMA_20" in df:
        fig.add_trace(go.Scatter(x=df.index, y=df["SMA_20"], name="SMA 20",
                                 line=dict(color="#60A5FA", width=1)), row=1, col=1)
    if "SMA_50" in df:
        fig.add_trace(go.Scatter(x=df.index, y=df["SMA_50"], name="SMA 50",
                                 line=dict(color="#F59E0B", width=1)), row=1, col=1)
    if "EMA_20" in df:
        fig.add_trace(go.Scatter(x=df.index, y=df["EMA_20"], name="EMA 20",
                                 line=dict(color="#A78BFA", width=1, dash="dot")), row=1, col=1)

    if "Volume" in df:
        colors = ["#34D399" if df["Close"].iloc[i] >= df["Open"].iloc[i] else "#EF4444"
                  for i in range(len(df))]
        fig.add_trace(go.Bar(x=df.index, y=df["Volume"], name="Volume",
                             marker_color=colors, opacity=0.6), row=2, col=1)

    fig.update_layout(**PLOTLY_LAYOUT, height=550, showlegend=True,
                      legend=dict(orientation="h", yanchor="bottom", y=1.02))
    fig.update_xaxes(rangeslider_visible=False)
    return fig


def _rsi_chart(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df["RSI_14"], name="RSI-14",
                             line=dict(color="#34D399", width=2)))
    fig.add_hline(y=70, line=dict(color="#EF4444", dash="dash", width=1))
    fig.add_hline(y=30, line=dict(color="#60A5FA", dash="dash", width=1))
    fig.add_hrect(y0=30, y1=70, fillcolor="#1E4D40", opacity=0.2)
    fig.update_layout(**PLOTLY_LAYOUT, height=250, yaxis_range=[0, 100])
    return fig


def _macd_chart(close: pd.Series) -> go.Figure | None:
    if len(close) < 35:
        return None
    from .analytics_extended import calculate_macd
    macd = calculate_macd(close.astype(float))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=close.index, y=macd.macd_line, name="MACD",
                             line=dict(color="#34D399", width=1.5)))
    fig.add_trace(go.Scatter(x=close.index, y=macd.signal_line, name="Signal",
                             line=dict(color="#EF4444", width=1.5)))
    colors = ["#34D399" if v >= 0 else "#EF4444" for v in macd.histogram]
    fig.add_trace(go.Bar(x=close.index, y=macd.histogram, name="Histogram",
                         marker_color=colors, opacity=0.6))
    fig.update_layout(**PLOTLY_LAYOUT, height=250)
    return fig


def _bollinger_chart(close: pd.Series) -> go.Figure | None:
    if len(close) < 20:
        return None
    from .analytics_extended import calculate_bollinger_bands
    bb = calculate_bollinger_bands(close.astype(float))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=close.index, y=bb.upper, name="Upper BB",
                             line=dict(color="#60A5FA", width=1, dash="dot")))
    fig.add_trace(go.Scatter(x=close.index, y=close, name="Close",
                             line=dict(color="#34D399", width=2)))
    fig.add_trace(go.Scatter(x=close.index, y=bb.lower, name="Lower BB",
                             line=dict(color="#60A5FA", width=1, dash="dot"),
                             fill="tonexty", fillcolor="rgba(96,165,250,0.05)"))
    fig.add_trace(go.Scatter(x=close.index, y=bb.middle, name="Middle",
                             line=dict(color="#F59E0B", width=1, dash="dash")))
    fig.update_layout(**PLOTLY_LAYOUT, height=300)
    return fig


def _portfolio_chart(history_df: pd.DataFrame | None, snap) -> go.Figure | None:
    """Simple equity curve placeholder using paper-trade marks."""
    if history_df is None or history_df.empty:
        return None
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=history_df.index, y=history_df["Close"], name="Price",
                             line=dict(color="#34D399", width=2)))
    fig.update_layout(**PLOTLY_LAYOUT, height=300, title="Price History")
    return fig


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------

def _page_command_center(text: dict, language: str) -> None:
    """Command Center — overview dashboard."""
    st.header("🎯 Command Center")
    st.caption("Quick overview of your market intelligence workspace.")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("### 📊 Market Data")
        st.markdown("Fetch and analyze stock data with technical indicators.")
        if st.button("Go to Market Overview", key="cc_market"):
            st.session_state.page = "Market Overview"
            st.rerun()
    with c2:
        st.markdown("### 🤖 AI Assistant")
        st.markdown("Ask questions about stocks and markets.")
        if st.button("Go to Voice Assistant", key="cc_voice"):
            st.session_state.page = "Voice Assistant"
            st.rerun()
    with c3:
        st.markdown("### 📈 Scanner")
        st.markdown("Find stocks matching technical criteria.")
        if st.button("Go to Stock Scanner", key="cc_scanner"):
            st.session_state.page = "Stock Scanner"
            st.rerun()

    st.divider()

    # Quick ticker lookup
    st.subheader("Quick Analysis")
    col_sym, col_per, col_btn = st.columns([3, 2, 1])
    with col_sym:
        symbol = st.text_input(text["symbol"], value="RELIANCE.NS", key="cc_symbol",
                               help="RELIANCE.NS, TCS.NS, INFY.NS, AAPL, MSFT").strip().upper()
    with col_per:
        period = st.selectbox(text["period"], ["3mo", "6mo", "1y", "2y", "5y"], index=2, key="cc_period")
    with col_btn:
        st.markdown("<br>", unsafe_allow_html=True)
        refresh = st.button(text["refresh"], type="primary", key="cc_refresh")

    if not symbol:
        st.warning("Enter a ticker symbol.")
        return

    if refresh:
        with st.spinner(f"Fetching {symbol}…"):
            try:
                downloaded = fetch_history(symbol, period)
                save_history(symbol, downloaded)
                st.success(f"✅ {len(downloaded):,} bars saved for {symbol}.")
            except (MarketDataError, ValueError, OSError) as exc:
                st.error(f"❌ {exc}")

    try:
        history = load_history(symbol)
    except (ValueError, OSError) as exc:
        st.error(f"Database error: {exc}")
        return
    if history.empty:
        st.info(text["no_data"])
        return

    analysis = build_indicators(history)
    latest = analysis.iloc[-1]
    close = float(latest["Close"])
    prev = float(analysis["Close"].iloc[-2]) if len(analysis) > 1 else None
    change = close - prev if prev else None

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Close", f"₹{close:,.2f}" if ".NS" in symbol or ".BO" in symbol else f"${close:,.2f}",
              None if change is None else f"{change:+,.2f}")
    m2.metric("RSI (14)", "—" if pd.isna(latest.get("RSI_14")) else f"{latest['RSI_14']:.1f}")
    m3.metric("Drawdown", f"{latest['Drawdown'] * 100:.1f}%")
    m4.metric("Volatility", "—" if pd.isna(latest.get("Volatility_20")) else f"{latest['Volatility_20'] * 100:.1f}%")
    m5.metric("Bars", f"{len(history):,}")

    st.caption(f"{symbol} · last bar: {analysis.index[-1].date()} · daily data may be delayed.")
    st.plotly_chart(_candlestick_chart(analysis, symbol), use_container_width=True)

    # Quick signals
    sr = generate_signal_report(symbol, history)
    direction_color = {"BULLISH": "🟢", "BEARISH": "🔴", "NEUTRAL": "⚪", "UNKNOWN": "⚫"}
    st.subheader(f"Signals: {direction_color.get(sr.overall_direction, '⚫')} {sr.overall_direction}")
    st.caption(sr.overall_explanation)
    with st.expander("Detailed signal breakdown"):
        for sig in sr.signals:
            emoji = direction_color.get(sig.direction, "⚫")
            st.markdown(f"{emoji} **{sig.indicator}**: `{sig.value}`")
            st.caption(f"{sig.explanation} · ⚠ {sig.limitations}")
    st.caption(sr.confidence_note)


def _page_voice_assistant(text: dict, language: str) -> None:
    """Voice Assistant — conversational interface."""
    st.header("🎙️ Voice Assistant")
    st.caption("Ask SOURYA about markets in Hindi or English. Type or speak your questions.")

    # Initialize conversation state
    if "conversation" not in st.session_state:
        st.session_state.conversation = ConversationState(language=language)

    conv: ConversationState = st.session_state.conversation
    conv.language = language

    # Speech input notice
    st.info(
        "🔊 **Voice Input**: To enable browser-based speech recognition, set "
        "`SOURYA_STT_PROVIDER=browser` in your environment. "
        "For AI-powered responses, configure `SOURYA_LLM_PROVIDER` and `SOURYA_LLM_API_KEY`.",
        icon="ℹ️"
    )

    # Display conversation history
    for msg in conv.messages:
        with st.chat_message(msg.role, avatar="👤" if msg.role == "user" else "☀️"):
            st.markdown(msg.content)

    # Chat input
    if user_input := st.chat_input("Ask SOURYA... (e.g., 'Analyze RELIANCE.NS' or 'Reliance ka trend kya hai?')"):
        with st.chat_message("user", avatar="👤"):
            st.markdown(user_input)
        with st.chat_message("assistant", avatar="☀️"):
            with st.spinner("Analyzing..."):
                response = process_message(user_input, conv)
            st.markdown(response)

    # Quick action buttons
    st.divider()
    st.caption("Quick commands:")
    qc1, qc2, qc3, qc4 = st.columns(4)
    with qc1:
        if st.button("📊 Analyze RELIANCE", key="qa_rel"):
            with st.chat_message("user", avatar="👤"):
                st.markdown("Analyze RELIANCE.NS")
            with st.chat_message("assistant", avatar="☀️"):
                with st.spinner("Analyzing..."):
                    r = process_message("Analyze RELIANCE.NS", conv)
                st.markdown(r)
    with qc2:
        if st.button("📈 Show Portfolio", key="qa_port"):
            with st.chat_message("user", avatar="👤"):
                st.markdown("Show my portfolio")
            with st.chat_message("assistant", avatar="☀️"):
                with st.spinner("Loading..."):
                    r = process_message("Show my portfolio", conv)
                st.markdown(r)
    with qc3:
        if st.button("🌐 Prediction Markets", key="qa_pred"):
            with st.chat_message("user", avatar="👤"):
                st.markdown("Show prediction markets")
            with st.chat_message("assistant", avatar="☀️"):
                with st.spinner("Loading..."):
                    r = process_message("Show prediction markets", conv)
                st.markdown(r)
    with qc4:
        if st.button("🗑️ Clear History", key="qa_clear"):
            st.session_state.conversation = ConversationState(language=language)
            st.rerun()


def _page_market_overview(text: dict, language: str) -> None:
    """Market Overview — key indices and watchlist."""
    st.header("🌐 Market Overview")
    st.caption("Key market indices and watchlist overview.")

    # Index cards
    st.subheader("Indices")
    idx_cols = st.columns(len(INDEX_WATCHLIST) + 2)
    all_indices = INDEX_WATCHLIST + ["^GSPC", "^DJI"]
    names = {"^NSEI": "NIFTY 50", "^BSESN": "SENSEX", "^NSEBANK": "Bank NIFTY", "^GSPC": "S&P 500", "^DJI": "Dow Jones"}
    for i, idx in enumerate(all_indices):
        with idx_cols[i]:
            try:
                h = load_history(idx)
                if not h.empty and len(h) > 1:
                    c = float(h["Close"].iloc[-1])
                    p = float(h["Close"].iloc[-2])
                    st.metric(names.get(idx, idx), f"{c:,.2f}", f"{c - p:+,.2f}")
                else:
                    st.metric(names.get(idx, idx), "No data", "")
            except Exception:
                st.metric(names.get(idx, idx), "No data", "")

    st.divider()

    # Watchlist selector
    st.subheader("Watchlist")
    wl_choice = st.selectbox("Select watchlist", ["India (NSE Top 20)", "US (Top 10)", "Crypto", "Custom"],
                             key="mo_watchlist")
    wl_map = {
        "India (NSE Top 20)": INDIA_WATCHLIST,
        "US (Top 10)": US_WATCHLIST,
        "Crypto": CRYPTO_WATCHLIST,
    }
    if wl_choice == "Custom":
        custom = st.text_input("Enter tickers (comma-separated)", "RELIANCE.NS,TCS.NS,INFY.NS")
        watchlist = [s.strip().upper() for s in custom.split(",") if s.strip()]
    else:
        watchlist = wl_map.get(wl_choice, INDIA_WATCHLIST)

    if st.button("🔄 Fetch All Data", key="mo_fetch_all"):
        progress = st.progress(0)
        for i, sym in enumerate(watchlist):
            try:
                d = fetch_history(sym, "1y")
                save_history(sym, d)
            except Exception:
                pass
            progress.progress((i + 1) / len(watchlist))
        st.success(f"Fetched data for {len(watchlist)} tickers.")
        st.rerun()

    report = run_scan(watchlist)
    if report.results:
        rows = []
        for r in report.results:
            rows.append({
                "Symbol": r.symbol,
                "Close": r.close,
                "Change %": r.change_1d_pct,
                "RSI": r.rsi_14,
                "Trend": r.trend,
                "Vol Ratio": r.volume_ratio,
                "MACD": r.macd_direction,
                "BB": r.bb_position,
                "Alerts": ", ".join(r.alerts) if r.alerts else "",
                "Last Date": r.last_date,
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.info(f"No cached data found. Click 'Fetch All Data' to download market data for the watchlist.")
    st.caption(f"Scanned: {report.scanned} · Skipped (no data): {report.skipped}")


def _page_stock_scanner(text: dict, language: str) -> None:
    """Stock Scanner — filter stocks by technical criteria."""
    st.header("🔍 Stock Scanner")
    st.caption("Find stocks matching specific technical conditions.")

    col1, col2 = st.columns([1, 3])
    with col1:
        st.subheader("Filters")
        wl = st.selectbox("Watchlist", ["India", "US", "Crypto", "All"], key="sc_wl")
        wl_map = {"India": INDIA_WATCHLIST, "US": US_WATCHLIST, "Crypto": CRYPTO_WATCHLIST,
                  "All": INDIA_WATCHLIST + US_WATCHLIST + CRYPTO_WATCHLIST}
        watchlist = wl_map[wl]

        scan_type = st.selectbox("Scan type", [
            "All stocks", "RSI oversold (< 30)", "RSI overbought (> 70)",
            "Uptrend", "Downtrend", "Unusual volume"
        ], key="sc_type")

        scan_btn = st.button("🔍 Run Scan", type="primary", key="sc_run")

    with col2:
        if scan_btn:
            kwargs: dict = {"watchlist": watchlist}
            if scan_type == "RSI oversold (< 30)":
                kwargs["filter_rsi_below"] = 30
            elif scan_type == "RSI overbought (> 70)":
                kwargs["filter_rsi_above"] = 70
            elif scan_type == "Uptrend":
                kwargs["filter_trend"] = "UPTREND"
            elif scan_type == "Downtrend":
                kwargs["filter_trend"] = "DOWNTREND"
            elif scan_type == "Unusual volume":
                kwargs["filter_unusual_volume"] = True

            with st.spinner("Scanning..."):
                report = run_scan(**kwargs)

            st.subheader(f"Results: {len(report.results)} stocks ({report.filter_used})")
            if report.results:
                rows = []
                for r in report.results:
                    rows.append({
                        "Symbol": r.symbol,
                        "Close": f"{r.close:,.2f}",
                        "Change %": f"{r.change_1d_pct:+.2f}",
                        "RSI": f"{r.rsi_14:.1f}" if r.rsi_14 is not None else "—",
                        "Trend": f"{r.trend} ({r.trend_strength})",
                        "Vol Ratio": f"{r.volume_ratio:.2f}×" if r.volume_ratio else "—",
                        "MACD": r.macd_direction,
                        "ATR %": f"{r.atr_pct:.2f}%" if r.atr_pct else "—",
                        "Alerts": ", ".join(r.alerts) if r.alerts else "—",
                    })
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            else:
                st.info("No stocks match the selected criteria. Try fetching data first.")
            st.caption(f"Scanned: {report.scanned} · Skipped: {report.skipped}")


def _page_quant_analytics(text: dict, language: str) -> None:
    """Quantitative Analytics — deep indicator analysis for a single ticker."""
    st.header("📐 Quant Analytics")
    st.caption("Deep technical indicator analysis.")

    symbol = st.text_input("Ticker", value="RELIANCE.NS", key="qa_sym").strip().upper()
    if not symbol:
        return

    try:
        history = load_history(symbol)
    except (ValueError, OSError) as exc:
        st.error(f"Database error: {exc}")
        return
    if history.empty:
        st.info(f"No cached data for {symbol}. Go to Market Overview to fetch data.")
        return

    analysis = build_indicators(history)
    close = analysis["Close"].astype(float)
    latest = analysis.iloc[-1]

    # Metrics row
    m1, m2, m3, m4 = st.columns(4)
    sharpe = calculate_sharpe_ratio(close)
    max_dd = calculate_max_drawdown(close)
    m1.metric("Sharpe Ratio", f"{sharpe:.2f}" if not pd.isna(sharpe) else "—")
    m2.metric("Max Drawdown", f"{max_dd * 100:.1f}%")
    trend = detect_trend(close)
    m3.metric("Trend", f"{trend.trend}")
    m4.metric("Strength", trend.strength)

    # Charts in tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["Candlestick", "RSI", "MACD", "Bollinger", "Volume"])

    with tab1:
        st.plotly_chart(_candlestick_chart(analysis, symbol), use_container_width=True)

    with tab2:
        if not pd.isna(latest.get("RSI_14")):
            st.plotly_chart(_rsi_chart(analysis), use_container_width=True)
        else:
            st.info("RSI needs at least 14 bars to calculate.")

    with tab3:
        macd_fig = _macd_chart(close)
        if macd_fig:
            st.plotly_chart(macd_fig, use_container_width=True)
        else:
            st.info("MACD needs at least 35 bars.")

    with tab4:
        bb_fig = _bollinger_chart(close)
        if bb_fig:
            st.plotly_chart(bb_fig, use_container_width=True)
        else:
            st.info("Bollinger Bands need at least 20 bars.")

    with tab5:
        if "Volume" in analysis:
            vratio = calculate_volume_ratio(analysis["Volume"])
            fig = go.Figure()
            colors = [("#34D399" if v >= 1.5 else "#EF4444" if v <= 0.5 else "#64748B")
                      for v in vratio.fillna(1)]
            fig.add_trace(go.Bar(x=analysis.index, y=analysis["Volume"], marker_color=colors,
                                 name="Volume", opacity=0.7))
            fig.update_layout(**PLOTLY_LAYOUT, height=300)
            st.plotly_chart(fig, use_container_width=True)

    # Signal report
    st.divider()
    sr = generate_signal_report(symbol, history)
    st.subheader("Signal Report")
    for sig in sr.signals:
        emoji = {"BULLISH": "🟢", "BEARISH": "🔴", "NEUTRAL": "⚪"}.get(sig.direction, "⚫")
        col_a, col_b = st.columns([1, 4])
        col_a.markdown(f"{emoji} **{sig.indicator}**")
        col_b.markdown(f"`{sig.value}` — {sig.explanation}")


def _page_prediction_markets(text: dict, language: str) -> None:
    """Prediction Markets — read-only view of active markets."""
    st.header("🔮 Prediction Markets")
    st.caption("Real-time prediction market data from Polymarket (read-only, no orders).")
    st.info("Provider: Polymarket Gamma API. These are prediction-market probabilities, not stock prices.", icon="ℹ️")

    limit = st.slider("Number of markets to load", 5, 50, 10, key="pm_limit")

    if st.button("🔄 Load Active Markets", type="primary", key="pm_load"):
        with st.spinner("Contacting Polymarket Gamma API…"):
            result = fetch_active_markets(limit=limit)
        if result.available:
            st.success(f"✅ {result.message}")
            if result.markets:
                for market in result.markets:
                    with st.container():
                        st.markdown(f"### {market.get('Question', 'N/A')}")
                        mc1, mc2, mc3 = st.columns(3)
                        mc1.markdown(f"**Outcomes**: {market.get('Outcomes', 'N/A')}")
                        mc2.markdown(f"**Probabilities**: {market.get('Probabilities', 'N/A')}")
                        vol = market.get("Volume")
                        mc3.markdown(f"**Volume**: {vol:,.0f}" if isinstance(vol, (int, float)) else "**Volume**: N/A")
                        liq = market.get("Liquidity")
                        end = market.get("End Date", "N/A")
                        url = market.get("URL", "")
                        st.caption(f"Liquidity: {liq:,.0f}" if isinstance(liq, (int, float)) else f"Liquidity: N/A")
                        st.caption(f"End date: {end}")
                        if url:
                            st.markdown(f"[View on Polymarket]({url})")
                        st.divider()
        else:
            st.warning(f"⚠️ {result.message}")

    st.caption("Data from Polymarket's public Gamma API. Availability depends on regional restrictions and API status.")


def _page_paper_trading(text: dict, language: str) -> None:
    """Paper Trading — simulated order entry and ledger."""
    st.header("💹 Paper Trading")
    st.caption("Virtual trading environment — no real money involved.")

    # Portfolio overview
    st.subheader("Portfolio")
    snap = portfolio_snapshot()
    p1, p2, p3, p4 = st.columns(4)
    curr = "₹" if language == "हिंदी" else "₹"
    p1.metric("Starting Cash", f"{curr}{snap.starting_cash:,.2f}")
    p2.metric("Available Cash", f"{curr}{snap.cash:,.2f}")
    p3.metric("Market Value", f"{curr}{snap.market_value:,.2f}")
    p4.metric("Total Equity", f"{curr}{snap.equity:,.2f}")

    pnl = snap.equity - snap.starting_cash
    pnl_pct = (pnl / snap.starting_cash * 100) if snap.starting_cash > 0 else 0
    st.metric("P&L", f"{curr}{pnl:+,.2f} ({pnl_pct:+.2f}%)")

    # Positions
    if not snap.positions.empty:
        st.subheader("Open Positions")
        st.dataframe(snap.positions, use_container_width=True, hide_index=True)

    st.divider()

    # Order entry
    st.subheader("Place Paper Order")
    st.caption("Hard controls: long-only · max 10% of equity per order · max 25% in one position · fee capped at 1%")

    with st.form("paper_order_form"):
        oc1, oc2 = st.columns(2)
        with oc1:
            order_symbol = st.text_input("Symbol", value="RELIANCE.NS", key="pt_sym").strip().upper()
            side = st.selectbox("Side", ["BUY", "SELL"], key="pt_side")
            quantity = st.number_input("Quantity", min_value=0.0001, value=1.0, step=1.0, key="pt_qty")
        with oc2:
            # Try to auto-fill price from cache
            default_price = 100.0
            if order_symbol:
                try:
                    h = load_history(order_symbol)
                    if not h.empty:
                        default_price = float(h["Close"].iloc[-1])
                except Exception:
                    pass
            price = st.number_input("Price", min_value=0.0001, value=default_price, key="pt_price")
            fee = st.number_input("Fee (₹)", min_value=0.0, value=0.0, key="pt_fee")
            note = st.text_input("Note (optional)", key="pt_note")

        submitted = st.form_submit_button("📝 Record Paper Trade", type="primary")

    if submitted:
        try:
            record_trade(order_symbol, side, float(quantity), float(price), float(fee), note)
            st.success("✅ Paper trade recorded in the local SQLite ledger.")
            st.rerun()
        except RiskError as exc:
            st.error(f"❌ Risk control: {exc}")

    # Trade history
    st.divider()
    st.subheader("Trade History")
    trades = list_trades()
    if not trades.empty:
        st.dataframe(trades.tail(30), use_container_width=True, hide_index=True)
    else:
        st.info("No paper trades recorded yet.")


def _page_portfolio(text: dict, language: str) -> None:
    """Portfolio — detailed portfolio view with allocation."""
    st.header("💼 Portfolio")
    st.caption("Paper portfolio analysis and allocation breakdown.")

    # Load all position prices
    snap = portfolio_snapshot()

    # Overview metrics
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Cash", f"₹{snap.cash:,.2f}")
    m2.metric("Invested", f"₹{snap.market_value:,.2f}")
    m3.metric("Total Equity", f"₹{snap.equity:,.2f}")
    pnl = snap.equity - snap.starting_cash
    m4.metric("Total P&L", f"₹{pnl:+,.2f}")

    if not snap.positions.empty:
        st.subheader("Position Details")
        positions = snap.positions.copy()
        positions["P&L"] = (positions["Last Price"] - positions["Average Cost"]) * positions["Quantity"]
        positions["P&L %"] = ((positions["Last Price"] / positions["Average Cost"]) - 1) * 100
        st.dataframe(positions, use_container_width=True, hide_index=True)

        # Allocation pie chart
        st.subheader("Allocation")
        fig = go.Figure(go.Pie(
            labels=list(positions["Symbol"]) + ["Cash"],
            values=list(positions["Market Value"]) + [snap.cash],
            hole=0.4,
            marker=dict(colors=["#34D399", "#60A5FA", "#F59E0B", "#A78BFA", "#EF4444",
                                "#EC4899", "#14B8A6", "#8B5CF6", "#64748B"]),
        ))
        fig.update_layout(**PLOTLY_LAYOUT, height=400, showlegend=True)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No open positions. Go to Paper Trading to place orders.")


def _page_research_reports(text: dict, language: str) -> None:
    """Research Reports — AI-powered analysis."""
    st.header("📝 Research Reports")
    st.caption("Generate data-grounded research reports for any ticker.")

    symbol = st.text_input("Ticker for research", value="RELIANCE.NS", key="rr_sym").strip().upper()
    query = st.text_area("Research question (optional)",
                         placeholder="E.g., 'What is the current trend and risk profile?'", key="rr_query")

    if st.button("📊 Generate Report", type="primary", key="rr_gen"):
        if not symbol:
            st.warning("Enter a ticker symbol.")
            return

        try:
            history = load_history(symbol)
        except (ValueError, OSError) as exc:
            st.error(f"Database error: {exc}")
            return
        if history.empty:
            st.info(f"No cached data for {symbol}. Fetch data from Market Overview first.")
            return

        with st.spinner("Generating research report…"):
            from .ai_research import generate_ai_research
            report = generate_ai_research(symbol, history, query or "")

        # Display signal report
        sr = report.signal_report
        st.subheader(f"Signal Summary: {sr.overall_direction}")
        st.markdown(sr.overall_explanation)

        for sig in sr.signals:
            emoji = {"BULLISH": "🟢", "BEARISH": "🔴", "NEUTRAL": "⚪"}.get(sig.direction, "⚫")
            st.markdown(f"{emoji} **{sig.indicator}**: `{sig.value}` — {sig.explanation}")

        st.divider()

        # AI Analysis
        st.subheader("AI Analysis")
        if report.llm_response.configured:
            st.markdown(report.llm_response.text)
            st.caption(f"Provider: {report.llm_response.provider} · Model: {report.llm_response.model}")
        else:
            st.warning(report.llm_response.text)

        # Rule-based research (always available)
        st.divider()
        st.subheader("Rule-Based Research")
        analysis = build_indicators(history)
        brief = create_research_brief(symbol, analysis)
        st.markdown(f"**Stance**: {brief.stance} · **Confidence**: {brief.confidence}")
        st.markdown("**Signals**: " + " ".join(brief.reasons))
        if brief.risks:
            st.warning("**Risks**: " + " ".join(brief.risks))

        st.divider()
        with st.expander("View raw data context sent to LLM"):
            st.text(report.data_context_summary)


def _page_settings(text: dict, language: str) -> None:
    """Settings — configuration and status."""
    st.header("⚙️ Settings")
    st.caption("Configuration status and system information.")

    from .config import load_config
    config = load_config()

    st.subheader("LLM Configuration")
    if config.llm.is_configured:
        st.success(f"✅ LLM configured: provider={config.llm.provider}, model={config.llm.model}")
    else:
        st.warning("⚠️ LLM not configured. Set SOURYA_LLM_PROVIDER and SOURYA_LLM_API_KEY.")
        with st.expander("How to configure"):
            st.markdown("""
            1. Create a `.env` file in the project root
            2. Add your API key:
            ```
            SOURYA_LLM_PROVIDER=google
            SOURYA_LLM_API_KEY=your-api-key-here
            SOURYA_LLM_MODEL=gemini-2.0-flash
            ```
            3. Restart the application
            """)

    st.subheader("Speech Configuration")
    if config.speech.stt_configured:
        st.success(f"✅ STT: {config.speech.stt_provider}")
    else:
        st.info("Speech-to-text: not configured (set SOURYA_STT_PROVIDER=browser)")
    if config.speech.tts_configured:
        st.success(f"✅ TTS: {config.speech.tts_provider}")
    else:
        st.info("Text-to-speech: not configured (set SOURYA_TTS_PROVIDER=browser)")

    st.subheader("Paper Trading")
    st.markdown(f"""
    - Default cash: ₹{config.trading.default_cash:,.2f}
    - Max order fraction: {config.trading.max_order_fraction:.0%}
    - Max position fraction: {config.trading.max_position_fraction:.0%}
    - Max fee fraction: {config.trading.max_fee_fraction:.0%}
    """)

    st.subheader("Database")
    st.markdown(f"Path: `{config.db_path}`")

    st.subheader("About")
    from . import __version__
    st.markdown(f"""
    **SOURYA Intelligence** v{__version__}
    - Illuminate the Markets
    - Python-powered local-first financial research
    - Paper trading only — no real money
    """)

    st.subheader("Environment Variables Reference")
    with st.expander("All supported variables"):
        st.code("""
# LLM (AI Research & Conversation)
SOURYA_LLM_PROVIDER=google          # google, openai, or none
SOURYA_LLM_API_KEY=your-key
SOURYA_LLM_MODEL=gemini-2.0-flash
SOURYA_LLM_BASE_URL=               # For OpenAI-compatible servers
SOURYA_LLM_MAX_TOKENS=2048
SOURYA_LLM_TEMPERATURE=0.3

# Speech-to-Text
SOURYA_STT_PROVIDER=browser         # browser or none
SOURYA_STT_LANGUAGE=hi-IN

# Text-to-Speech
SOURYA_TTS_PROVIDER=browser         # browser or none
SOURYA_TTS_LANGUAGE=hi-IN

# Paper Trading
SOURYA_DEFAULT_CASH=100000
SOURYA_MAX_ORDER_FRAC=0.10
SOURYA_MAX_POSITION_FRAC=0.25
SOURYA_MAX_FEE_FRAC=0.01

# General
SOURYA_LOG_LEVEL=INFO
        """)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

PAGES = {
    "Command Center": _page_command_center,
    "Voice Assistant": _page_voice_assistant,
    "Market Overview": _page_market_overview,
    "Stock Scanner": _page_stock_scanner,
    "Quant Analytics": _page_quant_analytics,
    "Prediction Markets": _page_prediction_markets,
    "Paper Trading": _page_paper_trading,
    "Portfolio": _page_portfolio,
    "Research Reports": _page_research_reports,
    "Settings": _page_settings,
}

PAGE_ICONS = {
    "Command Center": "🎯",
    "Voice Assistant": "🎙️",
    "Market Overview": "🌐",
    "Stock Scanner": "🔍",
    "Quant Analytics": "📐",
    "Prediction Markets": "🔮",
    "Paper Trading": "💹",
    "Portfolio": "💼",
    "Research Reports": "📝",
    "Settings": "⚙️",
}


def main() -> None:
    """Render the SOURYA Intelligence multi-page Streamlit application."""
    st.set_page_config(
        page_title="SOURYA Intelligence",
        page_icon="☀️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # Inject theme CSS
    st.markdown(EMERALD_CSS, unsafe_allow_html=True)

    # Initialize session state
    if "page" not in st.session_state:
        st.session_state.page = "Command Center"

    # Sidebar
    with st.sidebar:
        st.markdown("## ☀️ SOURYA")
        st.caption("Illuminate the Markets")
        st.divider()

        language = st.selectbox("Language / भाषा", ["English", "हिंदी"], key="lang")
        text = TEXT[language]
        st.divider()

        # Navigation
        for page_name in PAGES:
            icon = PAGE_ICONS.get(page_name, "📄")
            is_active = st.session_state.page == page_name
            label = f"**{icon} {page_name}**" if is_active else f"{icon} {page_name}"
            if st.button(label, key=f"nav_{page_name}", use_container_width=True,
                         type="primary" if is_active else "secondary"):
                st.session_state.page = page_name
                st.rerun()

        st.divider()
        st.caption(text["source"])
        st.caption(text["disclaimer"])

    # Render active page
    page_fn = PAGES.get(st.session_state.page, _page_command_center)
    page_fn(text, language)

    # Footer
    st.markdown(
        '<div class="disclaimer">'
        'SOURYA Intelligence · Research tool only · Not investment advice · No real trades'
        '</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
