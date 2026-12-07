from pathlib import Path

import pytest

from sourya_intelligence.paper_trading import (
    RiskError,
    portfolio_snapshot,
    record_trade,
)


def test_paper_ledger_records_buy_and_sell(tmp_path: Path) -> None:
    database = tmp_path / "ledger.db"
    record_trade("TEST", "BUY", quantity=10, price=100, db_path=database)
    snapshot = portfolio_snapshot({"TEST": 110}, db_path=database)
    assert snapshot.cash == 99_000
    assert snapshot.market_value == 1_100
    record_trade("TEST", "SELL", quantity=5, price=110, db_path=database)
    assert portfolio_snapshot({"TEST": 110}, db_path=database).positions.iloc[0]["Quantity"] == 5


def test_paper_ledger_rejects_oversized_order(tmp_path: Path) -> None:
    with pytest.raises(RiskError, match="maximum order-size"):
        record_trade("TEST", "BUY", quantity=101, price=100, db_path=tmp_path / "ledger.db")
