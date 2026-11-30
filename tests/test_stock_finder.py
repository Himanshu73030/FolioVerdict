import pandas as pd

import stock_finder
from stock_finder import (
    NSE_UNIVERSE,
    fetch_fundamentals_batch,
    fetch_stock_fundamentals,
    format_stock_ticker,
    load_batch_ohlcv,
    score_fundamentals,
)


def test_format_stock_ticker():
    assert format_stock_ticker(" reliance ") == "RELIANCE.NS"
    assert format_stock_ticker("TCS.NS") == "TCS.NS"
    assert format_stock_ticker("tcs.ns") == "TCS.NS"


def test_nse_universe_contains_at_least_35_formatted_tickers():
    assert len(NSE_UNIVERSE) >= 35
    assert all(ticker.endswith(".NS") for ticker in NSE_UNIVERSE)


def test_score_fundamentals_bounds():
    score = score_fundamentals({"returnOnEquity": 0.224, "trailingPE": 28.1})
    assert 0 <= score["fundamental_score"] <= 100


def test_score_fundamentals_bounds_extreme_values():
    score = score_fundamentals(
        {
            "returnOnEquity": float("inf"),
            "profitMargins": -100,
            "earningsGrowth": float("nan"),
            "trailingPE": -10,
            "priceToBook": 0,
            "debtToEquity": 1_000_000,
        }
    )
    assert 0 <= score["fundamental_score"] <= 100


def test_financial_sector_de_exemption():
    normal = score_fundamentals(
        {"sector": "Industrials", "debtToEquity": 240.0, "returnOnEquity": 0.15}
    )
    financial = score_fundamentals(
        {"sector": "Financial Services", "debtToEquity": 240.0, "returnOnEquity": 0.15}
    )
    assert financial["fundamental_score"] >= normal["fundamental_score"]


def test_load_batch_ohlcv_empty_input():
    assert load_batch_ohlcv([]) == {}


def test_load_batch_ohlcv_returns_empty_frame_when_market_data_is_empty(monkeypatch):
    monkeypatch.setattr(stock_finder.yf, "download", lambda **kwargs: pd.DataFrame())

    result = load_batch_ohlcv(["NO_DATA_STOCK"])

    assert list(result) == ["NO_DATA_STOCK.NS"]
    assert result["NO_DATA_STOCK.NS"].empty


def test_load_batch_ohlcv_splits_downloads_into_batches_of_at_most_20(monkeypatch):
    batch_sizes = []

    def download(**kwargs):
        tickers = kwargs["tickers"]
        batch_sizes.append(len(tickers))
        return pd.DataFrame()

    monkeypatch.setattr(stock_finder.yf, "download", download)
    symbols = [f"STOCK{i}" for i in range(21)]

    result = load_batch_ohlcv(symbols)

    assert len(result) == 21
    assert batch_sizes == [20, 1]


def test_fetch_stock_fundamentals_returns_empty_mapping_when_yfinance_fails(monkeypatch):
    def raise_error(_symbol):
        raise RuntimeError("market data unavailable")

    monkeypatch.setattr(stock_finder.yf, "Ticker", raise_error)

    assert fetch_stock_fundamentals("NO_DATA_STOCK") == {}


def test_fetch_fundamentals_batch_returns_one_entry_per_normalized_symbol(monkeypatch):
    symbols = [f" stock{i} " for i in range(12)]
    monkeypatch.setattr(
        stock_finder,
        "fetch_stock_fundamentals",
        lambda symbol: {"ticker": symbol},
    )

    result = fetch_fundamentals_batch(symbols)

    normalized_symbols = [f"STOCK{i}.NS" for i in range(12)]
    assert list(result) == normalized_symbols
    assert len(result) == len(normalized_symbols)
    assert all(result[symbol] == {"ticker": symbol} for symbol in normalized_symbols)
