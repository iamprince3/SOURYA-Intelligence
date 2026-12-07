"""SQLite persistence for cached price history and paper-trading ledger."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "cache" / "sourya.db"


def get_connection(db_path: str | Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Open a SQLite connection with foreign keys enabled."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def initialize_database(db_path: str | Path = DEFAULT_DB_PATH) -> None:
    """Create additive tables only; existing cache records are preserved."""
    with get_connection(db_path) as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS price_history (
                symbol TEXT NOT NULL, date TEXT NOT NULL,
                open REAL NOT NULL, high REAL NOT NULL, low REAL NOT NULL,
                close REAL NOT NULL, volume INTEGER NOT NULL,
                source TEXT NOT NULL DEFAULT 'Yahoo Finance via yfinance',
                fetched_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (symbol, date)
            );
            CREATE INDEX IF NOT EXISTS idx_price_history_date ON price_history(date);
            CREATE TABLE IF NOT EXISTS paper_accounts (
                account_id TEXT PRIMARY KEY,
                starting_cash REAL NOT NULL CHECK(starting_cash >= 0),
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS paper_trades (
                trade_id INTEGER PRIMARY KEY AUTOINCREMENT,
                account_id TEXT NOT NULL REFERENCES paper_accounts(account_id),
                traded_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                symbol TEXT NOT NULL,
                side TEXT NOT NULL CHECK(side IN ('BUY', 'SELL')),
                quantity REAL NOT NULL CHECK(quantity > 0),
                price REAL NOT NULL CHECK(price > 0),
                fee REAL NOT NULL DEFAULT 0 CHECK(fee >= 0),
                note TEXT NOT NULL DEFAULT ''
            );
            CREATE INDEX IF NOT EXISTS idx_paper_trades_account ON paper_trades(account_id, traded_at);
            """
        )


def save_history(symbol: str, data: pd.DataFrame, db_path: str | Path = DEFAULT_DB_PATH) -> int:
    """Upsert valid OHLCV observations into the local price cache."""
    normalized = symbol.strip().upper()
    required = {"Open", "High", "Low", "Close", "Volume"}
    if not normalized or data.empty or required - set(data.columns):
        raise ValueError("A symbol and non-empty OHLCV data are required.")
    rows: list[tuple[object, ...]] = []
    for timestamp, row in data.iterrows():
        date = pd.Timestamp(timestamp)
        values = [float(row[column]) for column in ("Open", "High", "Low", "Close")]
        volume = float(row["Volume"])
        if pd.isna(date) or any(value <= 0 for value in values) or values[1] < values[2] or volume < 0:
            raise ValueError("Invalid OHLCV observation.")
        rows.append((normalized, date.date().isoformat(), *values, int(volume)))
    initialize_database(db_path)
    with get_connection(db_path) as connection:
        connection.executemany(
            """INSERT INTO price_history(symbol,date,open,high,low,close,volume,fetched_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(symbol,date) DO UPDATE SET open=excluded.open, high=excluded.high,
            low=excluded.low, close=excluded.close, volume=excluded.volume,
            fetched_at=CURRENT_TIMESTAMP""",
            rows,
        )
    return len(rows)


def load_history(symbol: str, db_path: str | Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Load locally cached OHLCV data for a ticker."""
    initialize_database(db_path)
    with get_connection(db_path) as connection:
        frame = pd.read_sql_query(
            """SELECT date AS Date, open AS Open, high AS High, low AS Low,
            close AS Close, volume AS Volume FROM price_history WHERE symbol = ? ORDER BY date""",
            connection,
            params=(symbol.strip().upper(),),
        )
    if not frame.empty:
        frame["Date"] = pd.to_datetime(frame["Date"], errors="raise")
        return frame.set_index("Date")
    return frame
