"""Long-only paper-trading ledger with pre-trade risk controls."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .database import DEFAULT_DB_PATH, get_connection, initialize_database


class RiskError(ValueError):
    """Raised when an order fails a local paper-trading risk constraint."""


@dataclass(frozen=True)
class RiskConfig:
    max_order_fraction: float = 0.10
    max_position_fraction: float = 0.25
    max_fee_fraction: float = 0.01


@dataclass(frozen=True)
class PortfolioSnapshot:
    starting_cash: float
    cash: float
    market_value: float
    equity: float
    positions: pd.DataFrame


DEFAULT_RISK = RiskConfig()


def ensure_account(account_id: str = "default", starting_cash: float = 100_000.0, db_path: str | Path = DEFAULT_DB_PATH) -> None:
    """Create a paper account once; never overwrite its original starting cash."""
    if starting_cash < 0:
        raise ValueError("Starting cash cannot be negative.")
    initialize_database(db_path)
    with get_connection(db_path) as connection:
        connection.execute(
            "INSERT OR IGNORE INTO paper_accounts(account_id, starting_cash) VALUES (?, ?)",
            (account_id, starting_cash),
        )


def _trades(account_id: str, db_path: str | Path) -> pd.DataFrame:
    with get_connection(db_path) as connection:
        return pd.read_sql_query(
            "SELECT traded_at, symbol, side, quantity, price, fee, note FROM paper_trades WHERE account_id = ? ORDER BY trade_id",
            connection,
            params=(account_id,),
        )


def portfolio_snapshot(
    prices: dict[str, float] | None = None,
    account_id: str = "default",
    db_path: str | Path = DEFAULT_DB_PATH,
) -> PortfolioSnapshot:
    """Value the ledger at supplied prices, falling back to average cost if unquoted."""
    ensure_account(account_id=account_id, db_path=db_path)
    with get_connection(db_path) as connection:
        row = connection.execute("SELECT starting_cash FROM paper_accounts WHERE account_id = ?", (account_id,)).fetchone()
    starting_cash = float(row["starting_cash"])
    trades = _trades(account_id, db_path)
    if trades.empty:
        positions = pd.DataFrame(columns=["Symbol", "Quantity", "Average Cost", "Last Price", "Market Value"])
        return PortfolioSnapshot(starting_cash, starting_cash, 0.0, starting_cash, positions)
    signed_cash = trades.apply(lambda row: -(row.quantity * row.price + row.fee) if row.side == "BUY" else row.quantity * row.price - row.fee, axis=1)
    cash = starting_cash + float(signed_cash.sum())
    quantities = trades.assign(signed=trades.apply(lambda row: row.quantity if row.side == "BUY" else -row.quantity, axis=1)).groupby("symbol", as_index=False)["signed"].sum()
    buys = trades[trades["side"] == "BUY"].assign(cost=lambda frame: frame["quantity"] * frame["price"])
    cost = buys.groupby("symbol", as_index=False).agg(cost=("cost", "sum"), bought=("quantity", "sum"))
    positions = quantities.merge(cost, on="symbol", how="left")
    positions = positions[positions["signed"] > 1e-9].copy()
    positions["average_cost"] = positions["cost"] / positions["bought"]
    positions["last_price"] = positions["symbol"].map(prices or {}).fillna(positions["average_cost"])
    positions["market_value"] = positions["signed"] * positions["last_price"]
    positions = positions.rename(columns={"symbol": "Symbol", "signed": "Quantity", "average_cost": "Average Cost", "last_price": "Last Price", "market_value": "Market Value"})
    market_value = float(positions["Market Value"].sum())
    return PortfolioSnapshot(starting_cash, cash, market_value, cash + market_value, positions[["Symbol", "Quantity", "Average Cost", "Last Price", "Market Value"]])


def record_trade(
    symbol: str,
    side: str,
    quantity: float,
    price: float,
    fee: float = 0.0,
    note: str = "",
    account_id: str = "default",
    db_path: str | Path = DEFAULT_DB_PATH,
    risk: RiskConfig = DEFAULT_RISK,
) -> None:
    """Validate and record a simulated long-only trade atomically."""
    normalized_symbol, normalized_side = symbol.strip().upper(), side.strip().upper()
    if not normalized_symbol or normalized_side not in {"BUY", "SELL"}:
        raise RiskError("Use a symbol and BUY or SELL.")
    if quantity <= 0 or price <= 0 or fee < 0:
        raise RiskError("Quantity and price must be positive; fee cannot be negative.")
    notional = quantity * price
    if fee > notional * risk.max_fee_fraction:
        raise RiskError("Fee exceeds the configured maximum fee fraction.")
    snapshot = portfolio_snapshot({normalized_symbol: price}, account_id, db_path)
    equity = max(snapshot.equity, 0.01)
    if normalized_side == "BUY":
        current_value = float(snapshot.positions.loc[snapshot.positions["Symbol"] == normalized_symbol, "Market Value"].sum())
        if notional > equity * risk.max_order_fraction:
            raise RiskError("Order exceeds the maximum order-size risk limit.")
        if current_value + notional > equity * risk.max_position_fraction:
            raise RiskError("Order exceeds the maximum single-position allocation.")
        if notional + fee > snapshot.cash:
            raise RiskError("Insufficient paper cash for this order.")
    else:
        held = float(snapshot.positions.loc[snapshot.positions["Symbol"] == normalized_symbol, "Quantity"].sum())
        if quantity > held + 1e-9:
            raise RiskError("Cannot sell more than the paper portfolio holds.")
    with get_connection(db_path) as connection:
        connection.execute(
            "INSERT INTO paper_trades(account_id, symbol, side, quantity, price, fee, note) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (account_id, normalized_symbol, normalized_side, quantity, price, fee, note.strip()),
        )


def list_trades(account_id: str = "default", db_path: str | Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Return the immutable paper-trade ledger in chronological order."""
    ensure_account(account_id=account_id, db_path=db_path)
    return _trades(account_id, db_path)
