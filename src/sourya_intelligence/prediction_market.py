"""Read-only Polymarket Gamma API adapter with explicit unavailable status."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

GAMMA_API_URL = "https://gamma-api.polymarket.com/markets"


@dataclass(frozen=True)
class PredictionMarketResult:
    available: bool
    source: str
    message: str
    markets: tuple[dict[str, object], ...] = ()


def _as_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return []
        return parsed if isinstance(parsed, list) else []
    return []


def fetch_active_markets(limit: int = 10, timeout: float = 8.0) -> PredictionMarketResult:
    """Fetch active prediction markets from Polymarket's public Gamma API.

    The function never manufactures records: network, HTTP, and schema failures
    return an unavailable result with the reason for the UI to show.
    """
    safe_limit = max(1, min(int(limit), 50))
    url = f"{GAMMA_API_URL}?{urlencode({'active': 'true', 'closed': 'false', 'limit': safe_limit, 'order': 'volume_24hr', 'ascending': 'false'})}"
    request = Request(url, headers={"Accept": "application/json", "User-Agent": "SOURYA-Intelligence/0.2"})
    try:
        with urlopen(request, timeout=timeout) as response:  # nosec B310: fixed HTTPS endpoint
            payload = json.loads(response.read().decode("utf-8"))
    except (HTTPError, URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
        return PredictionMarketResult(False, "Polymarket Gamma API", f"Prediction-market data unavailable: {exc}")
    if not isinstance(payload, list):
        return PredictionMarketResult(False, "Polymarket Gamma API", "Prediction-market API returned an unexpected response.")
    markets: list[dict[str, object]] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        outcomes, prices = _as_list(item.get("outcomes")), _as_list(item.get("outcomePrices"))
        market = {
            "Question": str(item.get("question") or item.get("groupItemTitle") or "Untitled market"),
            "Outcomes": " / ".join(map(str, outcomes)) or "Not provided",
            "Probabilities": " / ".join(f"{float(value) * 100:.1f}%" for value in prices if _is_number(value)) or "Not provided",
            "Volume": _number(item.get("volume")),
            "Liquidity": _number(item.get("liquidity")),
            "End Date": str(item.get("endDate") or "Not provided"),
            "URL": f"https://polymarket.com/event/{item['eventSlug']}" if item.get("eventSlug") else "",
        }
        markets.append(market)
    return PredictionMarketResult(True, "Polymarket Gamma API", f"Loaded {len(markets)} active market records.", tuple(markets))


def _is_number(value: object) -> bool:
    try:
        float(str(value))
    except (TypeError, ValueError):
        return False
    return True


def _number(value: object) -> float | None:
    return float(str(value)) if _is_number(value) else None
