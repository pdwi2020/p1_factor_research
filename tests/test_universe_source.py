from __future__ import annotations

import io

import pandas as pd
from pandas.testing import assert_frame_equal

from p1 import universe_source


def test_normalize_tickers() -> None:
    tickers = [" brk.b ", "AAPL", "BRK.B", " brk b ", " msft ", ""]

    normalized = universe_source.normalize_tickers(tickers)

    assert normalized == ["BRK-B", "AAPL", "MSFT"]


def test_fetch_sp500_parsed(monkeypatch) -> None:
    columns = pd.MultiIndex.from_tuples(
        [
            ("Ticker symbol", "Symbol"),
            ("Security", "Security"),
            ("GICS", "GICS Sector"),
        ]
    )
    fake_table = pd.DataFrame(
        [
            ["BRK.B", "Berkshire Hathaway", "Financials"],
            ["MSFT", "Microsoft", "Information Technology"],
        ],
        columns=columns,
    )
    captured: dict[str, object] = {}

    class FakeResponse:
        text = "<table><tr><td>fake</td></tr></table>"

    def fake_get(url: str, headers: dict[str, str] | None = None, **kwargs) -> FakeResponse:
        captured["url"] = url
        captured["headers"] = headers or {}
        captured["kwargs"] = kwargs
        return FakeResponse()

    def fake_read_html(source) -> list[pd.DataFrame]:
        captured["source"] = source
        return [fake_table]

    monkeypatch.setattr(universe_source.requests, "get", fake_get)
    monkeypatch.setattr(universe_source.pd, "read_html", fake_read_html)

    result = universe_source.fetch_sp500_from_wikipedia()

    assert captured["url"] == universe_source.SP500_WIKI_URL
    assert captured["headers"] == {
        "User-Agent": "Mozilla/5.0 (compatible; p1-factor-research/1.0)"
    }
    assert isinstance(captured["source"], io.StringIO)
    assert captured["source"].getvalue() == FakeResponse.text
    assert result.columns.tolist() == ["ticker", "name", "sector", "weight_pct", "shares"]
    assert result["ticker"].tolist() == ["BRK-B", "MSFT"]
    assert result["name"].tolist() == ["Berkshire Hathaway", "Microsoft"]
    assert result["weight_pct"].isna().all()
    assert result["shares"].isna().all()


def test_fetch_iwv_parsed(monkeypatch) -> None:
    expected = [
        {
            "ticker": "AAPL",
            "name": "Apple Inc",
            "sector": "Information Technology",
            "weight_pct": 3.5,
            "shares": 100,
        },
        {
            "ticker": "MSFT",
            "name": "Microsoft Corp",
            "sector": "Information Technology",
            "weight_pct": 2.8,
            "shares": 80,
        },
    ]

    for shares_column, metadata_rows in (("Quantity", 3), ("Shares", 11)):
        metadata = [f"metadata row {index}" for index in range(metadata_rows)]
        payload = "\n".join(
            metadata
            + [
                f"Ticker,Name,Sector,Asset Class,Weight (%),{shares_column}",
                'AAPL,Apple Inc,Information Technology,Equity,3.5,"1,234.00"',
                ",Missing,Information Technology,Equity,1.0,50",
                "BIL,Cash Placeholder,Cash and/or Derivatives,Cash,0.2,10",
                "MSFT,Microsoft Corp,Information Technology,Equity,2.8,80",
            ]
        )

        class FakeResponse:
            status_code = 200
            text = payload

        monkeypatch.setattr(universe_source.requests, "get", lambda *args, **kwargs: FakeResponse())

        result = universe_source.fetch_ishares_iwv_holdings()

        assert result.to_dict(orient="records") == [
            {**expected[0], "shares": 1234.0},
            expected[1],
        ]


def test_fetch_iwv_normalizes_space_separated_ticker(monkeypatch) -> None:
    payload = "\n".join(
        [
            "iShares Russell 3000 ETF",
            "Ticker,Name,Sector,Asset Class,Weight (%),Quantity",
            '"BRK B",Berkshire Hathaway,Financials,Equity,1.2,"10,000.00"',
        ]
    )

    class FakeResponse:
        status_code = 200
        text = payload

    monkeypatch.setattr(universe_source.requests, "get", lambda *args, **kwargs: FakeResponse())

    result = universe_source.fetch_ishares_iwv_holdings()

    assert result.loc[0, "ticker"] == "BRK-B"
    assert result.loc[0, "shares"] == 10_000.0


def test_fetch_sp500_sets_user_agent(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class FakeResponse:
        text = "<table><tr><td>fake</td></tr></table>"

    def fake_get(url: str, headers: dict[str, str] | None = None, **kwargs) -> FakeResponse:
        captured["url"] = url
        captured["headers"] = headers or {}
        captured["kwargs"] = kwargs
        return FakeResponse()

    fake_table = pd.DataFrame([["AAPL", "Apple Inc", "Information Technology"]], columns=["Symbol", "Security", "GICS Sector"])

    monkeypatch.setattr(universe_source.requests, "get", fake_get)
    monkeypatch.setattr(universe_source.pd, "read_html", lambda _: [fake_table])

    universe_source.fetch_sp500_from_wikipedia()

    assert captured["url"] == universe_source.SP500_WIKI_URL
    assert "User-Agent" in captured["headers"]


def test_get_universe_fallback_to_sp500(monkeypatch, caplog) -> None:
    expected = pd.DataFrame(
        [
            {
                "ticker": "AAPL",
                "name": "Apple Inc",
                "sector": "Information Technology",
                "weight_pct": float("nan"),
                "shares": float("nan"),
            }
        ]
    )

    def _raise() -> pd.DataFrame:
        raise RuntimeError("IWV holdings HTTP 500")

    monkeypatch.setattr(universe_source, "fetch_ishares_iwv_holdings", _raise)
    monkeypatch.setattr(universe_source, "fetch_sp500_from_wikipedia", lambda: expected)

    with caplog.at_level("WARNING"):
        result = universe_source.get_universe(source="iwv", fallback=True)

    assert_frame_equal(result, expected)
    assert "falling back to S&P 500" in caplog.text
