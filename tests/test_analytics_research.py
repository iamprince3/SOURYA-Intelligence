import numpy as np
import pandas as pd

from sourya_intelligence.analytics import build_indicators
from sourya_intelligence.research import create_research_brief


def test_indicators_and_positive_trend_brief() -> None:
    index = pd.date_range("2025-01-01", periods=80, freq="B")
    close = pd.Series(np.linspace(100, 160, 80), index=index)
    history = pd.DataFrame({"Open": close, "High": close + 2, "Low": close - 2, "Close": close, "Volume": 1000})
    indicators = build_indicators(history)

    assert indicators["SMA_50"].notna().sum() == 31
    brief = create_research_brief("TEST", indicators)
    assert brief.stance == "WATCH / POSITIVE"
    assert brief.confidence == "MEDIUM"


def test_short_history_is_explicitly_insufficient() -> None:
    history = pd.DataFrame({"Close": [100.0, 101.0]})
    brief = create_research_brief("TEST", history)
    assert brief.stance == "INSUFFICIENT_DATA"
