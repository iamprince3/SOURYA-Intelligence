from sourya_intelligence import prediction_market


def test_prediction_market_reports_unavailable_without_fabrication(monkeypatch) -> None:
    def offline(*args, **kwargs):
        raise OSError("offline")

    monkeypatch.setattr(prediction_market, "urlopen", offline)
    result = prediction_market.fetch_active_markets()
    assert result.available is False
    assert result.markets == ()
