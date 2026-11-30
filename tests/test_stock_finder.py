import pandas as pd
import numpy as np

import stock_finder
from stock_finder import (
    NSE_UNIVERSE,
    detect_chart_patterns,
    fetch_fundamentals_batch,
    fetch_stock_fundamentals,
    format_stock_ticker,
    load_batch_ohlcv,
    score_fundamentals,
)


def make_double_bottom_frame():
    close = np.array([
        100, 96, 92, 88, 84, 80, 84, 88, 92, 96,
        92, 86, 82, 80, 84, 88, 94, 98, 102, 104,
    ], dtype=float)
    high = close + 1.0
    low = close - 1.0
    return pd.DataFrame(
        {
            "Open": close,
            "High": high,
            "Low": low,
            "Close": close,
            "Adj Close": close,
            "Volume": np.full(len(close), 1_000_000),
        }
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


def test_detect_chart_patterns_geometry():
    frame = make_double_bottom_frame()
    result = detect_chart_patterns(frame)
    assert result["pattern_name"] == "Double Bottom (W Reversal)"
    assert result["entry"] > 0
    assert result["stop_loss"] > 0
    assert result["target"] > result["entry"]
    assert result["risk_reward_ratio"] > 0
    assert set(result["overlay_geometry"]) >= {
        "pivot_points",
        "resistance_line",
        "support_line",
    }


def test_detect_chart_patterns_uses_six_bar_pivot_distance(monkeypatch):
    original_find_peaks = stock_finder.scipy.signal.find_peaks
    distances = []

    def find_peaks(*args, **kwargs):
        distances.append(kwargs.get("distance"))
        return original_find_peaks(*args, **kwargs)

    monkeypatch.setattr(stock_finder.scipy.signal, "find_peaks", find_peaks)

    detect_chart_patterns(make_double_bottom_frame())

    assert distances == [6, 6]


def test_detect_chart_patterns_rejects_stale_double_bottom():
    frame = make_double_bottom_frame()
    stale_prices = np.full(40, 99.0)
    stale = pd.DataFrame({
        "Open": stale_prices,
        "High": stale_prices + 1.0,
        "Low": stale_prices - 1.0,
        "Close": stale_prices,
        "Adj Close": stale_prices,
        "Volume": np.full(len(stale_prices), 1_000_000),
    })

    result = detect_chart_patterns(pd.concat([frame, stale], ignore_index=True))

    assert not result["pattern_name"].startswith("Double Bottom")


def test_detect_chart_patterns_rejects_double_bottom_far_from_neckline():
    frame = make_double_bottom_frame()
    breakout_prices = np.array([108, 114, 120, 126], dtype=float)
    breakout = pd.DataFrame({
        "Open": breakout_prices,
        "High": breakout_prices + 1.0,
        "Low": breakout_prices - 1.0,
        "Close": breakout_prices,
        "Adj Close": breakout_prices,
        "Volume": np.full(len(breakout_prices), 1_000_000),
    })

    result = detect_chart_patterns(pd.concat([frame, breakout], ignore_index=True))

    assert not result["pattern_name"].startswith("Double Bottom")


def test_detect_chart_patterns_flat_and_downtrend_fallback_are_bounded():
    flat_close = pd.Series([50.0] * 40)
    flat = pd.DataFrame({
        "Open": flat_close,
        "High": flat_close + 0.5,
        "Low": flat_close - 0.5,
        "Close": flat_close,
        "Volume": [1000] * 40,
    })
    flat_result = detect_chart_patterns(flat)

    down_close = pd.Series([100 - i for i in range(40)], dtype=float)
    down = pd.DataFrame({
        "Open": down_close,
        "High": down_close + 0.5,
        "Low": down_close - 0.5,
        "Close": down_close,
        "Volume": [1000] * 40,
    })
    down_result = detect_chart_patterns(down)

    for result in (flat_result, down_result):
        numbers = [
            result["confidence_score"],
            result["entry"],
            result["stop_loss"],
            result["target"],
            result["risk_reward_ratio"],
        ]
        assert all(np.isfinite(numbers))
        assert 0 <= result["confidence_score"] <= 100
        assert result["risk_reward_ratio"] > 0
