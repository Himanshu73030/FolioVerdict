"""Unit tests for stock_engine multi-horizon stock screener."""

import numpy as np
import pandas as pd
import pytest

from stock_engine import (
    DEFAULT_WATCHLIST,
    analyze_stock,
    analyze_watchlist,
    evaluate_intraday,
    evaluate_long_term,
    evaluate_short_term,
    format_ticker,
    score_to_rating,
)


def test_format_ticker():
    assert format_ticker("reliance") == "RELIANCE.NS"
    assert format_ticker("tcs.ns") == "TCS.NS"
    assert format_ticker("AAPL") == "AAPL.NS"
    assert format_ticker("AAPL.US") == "AAPL.US"
    assert format_ticker("^NSEI") == "^NSEI"
    assert format_ticker("") == ""


def test_score_to_rating():
    assert score_to_rating(85) == "Strong Buy"
    assert score_to_rating(80) == "Strong Buy"
    assert score_to_rating(65) == "Buy"
    assert score_to_rating(60) == "Buy"
    assert score_to_rating(50) == "Hold"
    assert score_to_rating(40) == "Hold"
    assert score_to_rating(35) == "Sell"
    assert score_to_rating(20) == "Sell"
    assert score_to_rating(15) == "Strong Sell"


def test_analyze_stock_single():
    result = analyze_stock("RELIANCE.NS")
    assert result["ticker"] == "RELIANCE.NS"
    assert result["current_price"] > 0
    assert "intraday" in result
    assert "short_term" in result
    assert "long_term" in result

    for horizon in ["intraday", "short_term", "long_term"]:
        h = result[horizon]
        assert 0.0 <= h["score"] <= 100.0
        assert h["rating"] in ["Strong Buy", "Buy", "Hold", "Sell", "Strong Sell"]
        assert h["atr_stop_loss"] >= 0
        assert h["atr_target"] >= h["atr_stop_loss"]
        assert isinstance(h["signals"], dict)
        assert len(h["signals"]) > 0


def test_analyze_watchlist_batch():
    batch = ["RELIANCE.NS", "TCS.NS"]
    results = analyze_watchlist(batch)
    assert len(results) == 2
    assert results[0]["ticker"] == "RELIANCE.NS"
    assert results[1]["ticker"] == "TCS.NS"
    assert results[0]["intraday"]["score"] >= 0


def test_evaluators_with_empty_data():
    empty_df = pd.DataFrame()
    intra = evaluate_intraday(empty_df)
    assert intra["score"] == 50.0
    assert intra["rating"] == "Hold"

    short = evaluate_short_term(empty_df)
    assert short["score"] == 50.0
    assert short["rating"] == "Hold"

    long = evaluate_long_term(empty_df, {}, "TEST.NS")
    assert 0.0 <= long["score"] <= 100.0


def test_daily_evaluators_ignore_trailing_nan_ohlc():
    dates = pd.date_range("2025-01-01", periods=120, freq="B")
    close = pd.Series(np.linspace(100, 130, len(dates)), index=dates)
    frame = pd.DataFrame(
        {
            "Open": close * 0.99,
            "High": close * 1.01,
            "Low": close * 0.98,
            "Close": close,
            "Volume": np.full(len(dates), 1000.0),
        },
        index=dates,
    )
    frame.loc[frame.index[-1], ["Open", "High", "Low", "Close"]] = np.nan

    short = evaluate_short_term(frame)
    long = evaluate_long_term(frame, {}, "TEST.NS")

    assert np.isfinite(short["score"])
    assert np.isfinite(long["score"])
