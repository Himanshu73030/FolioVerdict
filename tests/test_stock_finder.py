import pandas as pd
import numpy as np
import pytest

import stock_finder
from stock_finder import (
    NSE_UNIVERSE,
    detect_chart_patterns,
    fetch_fundamentals_batch,
    fetch_stock_fundamentals,
    format_stock_ticker,
    load_batch_ohlcv,
    find_stock_opportunities,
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


def test_detect_chart_patterns_drops_trailing_nan_ohlc():
    close = pd.Series(np.linspace(130.0, 100.0, 40), dtype=float)
    frame = pd.DataFrame({
        "Open": close * 0.99,
        "High": close * 1.01,
        "Low": close * 0.98,
        "Close": close,
        "Volume": np.full(40, 1000.0),
    })
    frame.loc[frame.index[-1], ["Open", "High", "Low", "Close"]] = np.nan

    result = detect_chart_patterns(frame)

    assert np.isfinite(result["entry"])
    assert result["entry"] == pytest.approx(float(close.iloc[-2]), abs=0.5)


def test_detect_chart_patterns_drops_trailing_partial_ohlc():
    close = pd.Series(np.linspace(130.0, 100.0, 40), dtype=float)
    frame = pd.DataFrame({
        "Open": close * 0.99,
        "High": close * 1.01,
        "Low": close * 0.98,
        "Close": close,
        "Volume": np.full(40, 1000.0),
    })
    frame.loc[frame.index[-1], ["High", "Low", "Open"]] = np.nan

    result = detect_chart_patterns(frame)

    assert np.isfinite(result["entry"])
    assert result["entry"] == pytest.approx(float(close.iloc[-2]), abs=0.5)


def _opportunity_data(monkeypatch):
    tickers = ["TECH", "QUALITY"]
    daily = {
        f"{ticker}.NS": pd.DataFrame(
            {
                "Open": [99.0, 100.0],
                "High": [101.0, 102.0 if ticker == "TECH" else 101.0],
                "Low": [98.0, 99.0],
                "Close": [100.0, 101.0 if ticker == "TECH" else 100.0],
                "Volume": [1000.0, 1200.0],
            }
        )
        for ticker in tickers
    }
    fundamentals = {
        "TECH.NS": {
            "sector": "Technology",
            "currentPrice": 101.0,
            "returnOnEquity": 0.05,
            "profitMargins": 0.05,
            "earningsGrowth": 0.10,
            "revenueGrowth": 0.10,
            "trailingPE": 45.0,
            "priceToBook": 5.0,
            "debtToEquity": 120.0,
        },
        "QUALITY.NS": {
            "sector": "Financial Services",
            "currentPrice": 101.0,
            "returnOnEquity": 0.35,
            "profitMargins": 0.30,
            "earningsGrowth": 0.25,
            "revenueGrowth": 0.25,
            "trailingPE": 15.0,
            "priceToBook": 1.5,
            "debtToEquity": 180.0,
        },
    }

    def pattern(frame):
        technical = float(frame["Close"].iloc[-1])
        is_tech = technical == 101.0
        return {
            "pattern_name": "Bull Flag" if is_tech else "Support Pullback",
            "pattern_category": "Continuation" if is_tech else "Pullback",
            "confidence_score": 95.0 if is_tech else 20.0,
            "entry": 102.0,
            "stop_loss": 98.25 if is_tech else 99.5,
            "target": 108.0 if is_tech else 103.0,
            "risk_reward_ratio": 2.0 if is_tech else 1.0,
            "overlay_geometry": {"support_line": {}, "resistance_line": {}},
            "rules_triggered": ["synthetic setup"],
        }

    monkeypatch.setattr(stock_finder, "load_batch_ohlcv", lambda symbols: daily)
    monkeypatch.setattr(
        stock_finder, "fetch_fundamentals_batch", lambda symbols: fundamentals
    )
    monkeypatch.setattr(stock_finder, "detect_chart_patterns", pattern)
    return tickers


def test_find_stock_opportunities_adapts_rank_to_investment_term(monkeypatch):
    universe = _opportunity_data(monkeypatch)

    medium = find_stock_opportunities("Medium-Term", universe=universe)
    long = find_stock_opportunities("Long-Term", universe=universe)

    assert medium.iloc[0]["Ticker"] == "TECH.NS"
    assert long.iloc[0]["Ticker"] == "QUALITY.NS"


def test_find_stock_opportunities_uses_exact_term_weight_maps():
    assert stock_finder._TERM_WEIGHTS == {
        "intraday": {
            "fundamental": 0.10,
            "technical": 0.50,
            "risk_reward": 0.40,
        },
        "short-term": {
            "fundamental": 0.25,
            "technical": 0.35,
            "risk_reward": 0.40,
        },
        "medium-term": {
            "fundamental": 0.45,
            "technical": 0.25,
            "risk_reward": 0.30,
        },
        "long-term": {
            "fundamental": 0.70,
            "technical": 0.15,
            "risk_reward": 0.15,
        },
    }


@pytest.mark.parametrize(
    "investment_term",
    [
        "Short-Term (Swing)",
        "Short-Term / Swing (2–12 Weeks)",
        "Short-Term (Swing 1-12W)",
        "Short-Term (Swing 1-12 Weeks)",
    ],
)
def test_find_stock_opportunities_accepts_short_term_swing_aliases(
    investment_term, monkeypatch
):
    universe = _opportunity_data(monkeypatch)

    alias_scores = find_stock_opportunities(investment_term, universe=universe)[
        "Match Score"
    ].tolist()
    short_term_scores = find_stock_opportunities("Short-Term", universe=universe)[
        "Match Score"
    ].tolist()

    assert alias_scores == short_term_scores


def test_find_stock_opportunities_applies_sector_pattern_and_score_filters(monkeypatch):
    universe = _opportunity_data(monkeypatch)

    filtered = find_stock_opportunities(
        "Medium-Term",
        {
            "sector": ["Financial Services"],
            "pattern": "Support",
            "min_match_score": 40,
        },
        universe=universe,
    )

    assert list(filtered["Ticker"]) == ["QUALITY.NS"]
    assert set(filtered.columns) == set(stock_finder._OPPORTUNITY_COLUMNS)
    assert {
        "Ticker",
        "Cap Tier",
        "Mkt Cap (₹ Cr)",
        "Sector",
        "CMP (₹)",
        "Match Score",
        "Fundamental Score",
        "Detected Pattern",
        "Pattern Category",
        "Pattern Confidence (%)",
        "ROE (%)",
        "P/E",
        "Debt/Equity",
        "Rev Growth (%)",
        "Entry (₹)",
        "Stop Loss (₹)",
        "Target (₹)",
        "Entry / Target (₹)",
        "R:R",
        "Downside Risk Score",
        "Downside Risk Tier",
        "Downside Risk",
        "1Y Max DD (%)",
        "95% Mo. CVaR (%)",
        "Downside Beta",
        "SL Risk (%)",
        "Daily Liq (₹ Cr)",
        "Max Alloc (%)",
        "conviction_verdict",
        "overlay_geometry",
        "fundamental_strengths",
        "technical_rules",
    } <= set(filtered.columns)
    assert find_stock_opportunities(
        "Medium-Term",
        {
            "sector": ["Financial Services"],
            "pattern": "Support",
            "min_match_score": 100,
        },
        universe=universe,
    ).empty


def test_find_stock_opportunities_filters_by_detected_pattern_category(monkeypatch):
    universe = _opportunity_data(monkeypatch)

    filtered = find_stock_opportunities(
        "Medium-Term",
        {"pattern": "Pullback"},
        universe=universe,
    )

    assert list(filtered["Ticker"]) == ["QUALITY.NS"]
    assert filtered.iloc[0]["Pattern Category"] == "Pullback"


def test_find_stock_opportunities_preserves_pattern_trade_geometry(monkeypatch):
    universe = _opportunity_data(monkeypatch)

    frame = find_stock_opportunities("Medium-Term", universe=universe)

    tech = frame.set_index("Ticker").loc["TECH.NS"]
    quality = frame.set_index("Ticker").loc["QUALITY.NS"]
    assert (tech["Entry (₹)"], tech["Stop Loss (₹)"], tech["Target (₹)"]) == (
        102.0,
        98.25,
        108.0,
    )
    assert (quality["Entry (₹)"], quality["Stop Loss (₹)"], quality["Target (₹)"]) == (
        102.0,
        99.5,
        103.0,
    )


def test_find_stock_opportunities_returns_empty_schema_when_data_unavailable(monkeypatch):
    monkeypatch.setattr(stock_finder, "load_batch_ohlcv", lambda _symbols: {})
    monkeypatch.setattr(stock_finder, "fetch_fundamentals_batch", lambda _symbols: {})

    frame = find_stock_opportunities("Medium-Term", universe=["MISSING"])

    assert frame.empty
    assert list(frame.columns) == stock_finder._OPPORTUNITY_COLUMNS
    assert "Downside Risk Score" in frame.columns
    assert "Cap Tier" in frame.columns


def test_find_stock_opportunities_uses_fundamental_price_fallback(monkeypatch):
    def unavailable(_symbols):
        raise RuntimeError("market data unavailable")

    monkeypatch.setattr(stock_finder, "load_batch_ohlcv", unavailable)
    monkeypatch.setattr(
        stock_finder,
        "fetch_fundamentals_batch",
        lambda _symbols: {
            "FALLBACK.NS": {
                "sector": "Industrials",
                "currentPrice": 55.0,
            }
        },
    )

    frame = find_stock_opportunities("Medium-Term", universe=["FALLBACK"])

    assert list(frame["Ticker"]) == ["FALLBACK.NS"]
    assert frame.iloc[0]["CMP (₹)"] == 55.0
    assert frame.iloc[0]["Detected Pattern"] == "Insufficient Data"


def test_find_stock_opportunities_intraday_uses_vwap_rvol_and_rsi(monkeypatch):
    universe = _opportunity_data(monkeypatch)
    closes = np.linspace(100.0, 104.0, 20)
    intraday = pd.DataFrame(
        {
            "Open": closes,
            "High": closes + 0.2,
            "Low": closes - 0.2,
            "Close": closes,
            "Volume": [1000.0] * 19 + [3000.0],
        }
    )
    monkeypatch.setattr(
        stock_finder,
        "load_batch_intraday_ohlcv",
        lambda symbols: {f"{symbol}.NS": intraday for symbol in ("TECH", "QUALITY")},
    )

    frame = find_stock_opportunities("Intraday", universe=universe)

    assert len(frame) == 2
    assert all(any("VWAP" in rule for rule in rules) for rules in frame["technical_rules"])
    assert all(any("RVOL" in rule for rule in rules) for rules in frame["technical_rules"])
    assert all(any("RSI" in rule for rule in rules) for rules in frame["technical_rules"])


def test_find_stock_opportunities_uses_neutral_intraday_fallback(monkeypatch):
    universe = _opportunity_data(monkeypatch)
    monkeypatch.setattr(stock_finder, "load_batch_intraday_ohlcv", lambda _symbols: {})

    frame = find_stock_opportunities("Intraday", universe=universe)

    assert all(
        rules == ["Intraday data unavailable; neutral technical score"]
        for rules in frame["technical_rules"]
    )


def test_find_stock_opportunities_term_validation():
    with pytest.raises(ValueError):
        find_stock_opportunities("Unknown-Term")


def test_get_all_cap_universe_curated_has_30_per_tier_and_datapattns():
    from stock_finder import get_all_cap_universe

    universe_df = get_all_cap_universe(mode="curated")

    assert list(universe_df["cap_bucket"].value_counts().reindex(["Large Cap", "Mid Cap", "Small Cap"]).values) == [30, 30, 30]
    assert len(universe_df["ticker"].unique()) == 90
    assert "DATAPATTNS.NS" in set(universe_df["ticker"])
    assert "DATA-PATTERNS.NS" not in set(universe_df["ticker"])


def test_get_all_cap_universe_extended_parses_official_csv_and_falls_back(monkeypatch):
    from stock_finder import _fetch_official_constituents_cached, get_all_cap_universe

    _fetch_official_constituents_cached.clear()

    class FakeResp:
        def __init__(self, text: str):
            self.text = text
            self.status_code = 200

        def raise_for_status(self):
            return None

    def fake_get(url, headers=None, timeout=None):
        assert timeout == 5
        assert headers and "User-Agent" in headers
        if "ind_nifty100list" in url:
            return FakeResp("Company Name,Industry,Symbol,Series,ISIN Code\nReliance,Oil Gas,RELIANCE,EQ,INE002A01018\n")
        if "ind_niftymidcap150list" in url:
            return FakeResp("Company Name,Industry,Symbol,Series,ISIN Code\nReliance,Oil Gas,RELIANCE,EQ,INE002A01018\nPersistent,IT,PERSISTENT,EQ,INE262H01013\n")
        return FakeResp("Company Name,Industry,Symbol,Series,ISIN Code\nCAMS,Financial Services,CAMS,EQ,INE596I01012\n")

    monkeypatch.setattr(stock_finder.requests, "get", fake_get)
    ext = get_all_cap_universe(mode="Extended Nifty 500 (Deep Scan)")
    assert set(ext["ticker"]) == {"RELIANCE.NS", "PERSISTENT.NS", "CAMS.NS"}
    # Overlap keeps highest cap tier
    assert ext.set_index("ticker").loc["RELIANCE.NS", "cap_bucket"] == "Large Cap"

    _fetch_official_constituents_cached.clear()

    def failing_get(*_args, **_kwargs):
        raise TimeoutError("blocked")

    monkeypatch.setattr(stock_finder.requests, "get", failing_get)
    fallback = get_all_cap_universe(mode="Extended Nifty 500 (Deep Scan)")
    assert len(fallback) == 90


def test_classify_amfi_cap_tier_thresholds_and_fallback():
    from stock_finder import classify_amfi_cap_tier

    tier, cap_cr = classify_amfi_cap_tier(106_300 * 1e7, fallback_tier="Mid Cap")
    assert tier == "Large Cap"
    assert cap_cr == pytest.approx(106_300.0)

    tier_mid, cap_mid = classify_amfi_cap_tier(33_500 * 1e7, fallback_tier="Small Cap")
    assert tier_mid == "Mid Cap"
    assert cap_mid == pytest.approx(33_500.0)

    tier_small, cap_small = classify_amfi_cap_tier(33_499 * 1e7, fallback_tier="Mid Cap")
    assert tier_small == "Small Cap"
    assert cap_small == pytest.approx(33_499.0)

    tier_fb, cap_fb = classify_amfi_cap_tier(None, fallback_tier="Mid Cap")
    assert tier_fb == "Mid Cap"
    assert np.isnan(cap_fb)


def test_compute_downside_risk_metrics_and_bounds():
    from stock_finder import compute_downside_risk

    dates = pd.date_range("2025-01-01", periods=120, freq="B")
    rng = np.random.default_rng(42)
    nifty_ret = rng.normal(0.0005, 0.01, len(dates))
    nifty_close = 24000.0 * np.cumprod(1.0 + nifty_ret)
    nifty_df = pd.DataFrame({"Close": nifty_close}, index=dates)

    # Low-beta defensive stock with good liquidity
    defensive_ret = 0.5 * nifty_ret + rng.normal(0.0003, 0.003, len(dates))
    def_close = 1000.0 * np.cumprod(1.0 + defensive_ret)
    def_df = pd.DataFrame(
        {
            "Open": def_close * 0.995,
            "High": def_close * 1.008,
            "Low": def_close * 0.992,
            "Close": def_close,
            "Volume": np.full(len(dates), 500_000.0),  # ~50 Cr/day
        },
        index=dates,
    )

    # High-beta volatile small cap with poor liquidity and deeper drawdown
    agg_ret = 1.8 * nifty_ret + rng.normal(-0.002, 0.006, len(dates))
    agg_close = 500.0 * np.cumprod(1.0 + agg_ret)
    agg_df = pd.DataFrame(
        {
            "Open": agg_close * 0.99,
            "High": agg_close * 1.03,
            "Low": agg_close * 0.97,
            "Close": agg_close,
            "Volume": np.full(len(dates), 40_000.0),  # ~2 Cr/day (< 3 Cr penalty)
        },
        index=dates,
    )

    def_risk = compute_downside_risk(
        def_df,
        nifty_df,
        entry_price=float(def_close[-1]),
        stop_loss=float(def_close[-1] * 0.94),
        cap_tier="Large Cap",
    )
    agg_risk = compute_downside_risk(
        agg_df,
        nifty_df,
        entry_price=float(agg_close[-1]),
        stop_loss=float(agg_close[-1] * 0.82),
        cap_tier="Small Cap",
    )

    assert def_risk["downside_beta"] < agg_risk["downside_beta"]
    assert def_risk["downside_risk_score"] < agg_risk["downside_risk_score"]
    assert def_risk["cvar_95_monthly_pct"] >= def_risk["var_95_monthly_pct"] >= 0.0
    assert def_risk["liquidity_caution"] is False
    assert agg_risk["liquidity_caution"] is True
    assert def_risk["max_position_pct"] <= 10.0
    assert agg_risk["max_position_pct"] <= 4.0
    if agg_risk["risk_tier"] == "Extreme Risk":
        assert agg_risk["max_position_pct"] <= 2.0


def test_compute_downside_risk_zero_division_and_monotonic_safety():
    from stock_finder import compute_downside_risk

    dates = pd.date_range("2025-01-01", periods=60, freq="B")
    close = np.linspace(100.0, 160.0, len(dates))
    up_df = pd.DataFrame(
        {
            "Open": close,
            "High": close + 1.0,
            "Low": close - 1.0,
            "Close": close,
            "Volume": np.zeros(len(dates)),
        },
        index=dates,
    )
    res = compute_downside_risk(up_df, None, cap_tier="Large Cap")
    numeric_keys = [
        "max_drawdown_pct",
        "downside_vol_pct",
        "sortino_ratio",
        "var_95_monthly_pct",
        "cvar_95_monthly_pct",
        "downside_beta",
        "stop_loss_risk_pct",
        "avg_daily_turnover_cr",
        "downside_risk_score",
        "max_position_pct",
    ]
    assert all(np.isfinite(res[k]) for k in numeric_keys)
    assert res["max_drawdown_pct"] == pytest.approx(0.0)
    assert res["var_95_monthly_pct"] == pytest.approx(0.0)
    assert res["cvar_95_monthly_pct"] == pytest.approx(0.0)

    empty_res = compute_downside_risk(pd.DataFrame(), pd.DataFrame(), cap_tier="Small Cap")
    assert all(np.isfinite(empty_res[k]) for k in numeric_keys)
    assert empty_res["max_position_pct"] <= 4.0


def test_load_stage1_ohlcv_uses_25_ticker_batches_and_benchmark(monkeypatch):
    from stock_finder import _download_stage1_batch_cached, load_stage1_ohlcv

    _download_stage1_batch_cached.clear()
    batch_sizes = []

    def fake_download(**kwargs):
        tickers = kwargs["tickers"]
        batch_sizes.append(len(tickers))
        assert kwargs.get("auto_adjust") is True
        assert kwargs.get("threads") is True
        return pd.DataFrame()

    monkeypatch.setattr(stock_finder.yf, "download", fake_download)
    symbols = [f"TEST{i}.NS" for i in range(26)]
    data, benchmark = load_stage1_ohlcv(symbols)

    assert len(data) == 26
    assert isinstance(benchmark, pd.DataFrame)
    assert all(size <= 25 for size in batch_sizes)
    assert any(size == 25 for size in batch_sizes)


def test_extended_mode_shortlists_top_20_per_cap_tier_before_stage2(monkeypatch):
    from stock_finder import find_stock_opportunities

    # Build 25 synthetic candidates per tier = 75 stocks total (> 60 max Stage 2 cap)
    universe_rows = []
    daily = {}
    dates = pd.date_range("2025-06-01", periods=60, freq="B")
    for tier in ("Large Cap", "Mid Cap", "Small Cap"):
        prefix = tier.split()[0].upper()
        for idx in range(25):
            sym = f"{prefix}{idx}.NS"
            universe_rows.append({"ticker": sym, "industry": "Technology", "cap_bucket": tier, "source": "nifty"})
            close = np.linspace(100.0, 110.0 + idx, len(dates))
            daily[sym] = pd.DataFrame(
                {
                    "Open": close * 0.99,
                    "High": close * 1.01,
                    "Low": close * 0.98,
                    "Close": close,
                    "Volume": np.full(len(dates), 2_000_000.0),
                },
                index=dates,
            )

    monkeypatch.setattr(stock_finder, "get_all_cap_universe", lambda mode="curated": pd.DataFrame(universe_rows))
    monkeypatch.setattr(stock_finder, "load_stage1_ohlcv", lambda symbols: (daily, pd.DataFrame()))
    fetched_batches = []

    def fake_fetch_fund_batch(symbols):
        fetched_batches.append(list(symbols))
        return {
            sym: {"sector": "Technology", "marketCap": 120_000 * 1e7, "returnOnEquity": 0.22, "trailingPE": 22.0}
            for sym in symbols
        }

    monkeypatch.setattr(stock_finder, "fetch_fundamentals_batch", fake_fetch_fund_batch)

    result = find_stock_opportunities("Medium-Term", scan_scope="Extended Nifty 500 (Deep Scan)")
    assert fetched_batches
    assert len(fetched_batches[0]) <= 60
    assert not result.empty


def test_conservative_vs_aggressive_risk_profile_adjusts_opportunity_score(monkeypatch):
    dates = pd.date_range("2025-06-01", periods=80, freq="B")
    steady_close = np.linspace(100.0, 120.0, len(dates))
    # Drawdown-heavy volatile stock
    volatile_close = np.concatenate([np.full(20, 150.0), np.linspace(150.0, 80.0, 30), np.linspace(80.0, 105.0, 30)])

    daily = {
        "STEADY.NS": pd.DataFrame(
            {"Open": steady_close, "High": steady_close * 1.01, "Low": steady_close * 0.99, "Close": steady_close, "Volume": np.full(len(dates), 1_000_000.0)},
            index=dates,
        ),
        "RISKY.NS": pd.DataFrame(
            {"Open": volatile_close, "High": volatile_close * 1.03, "Low": volatile_close * 0.97, "Close": volatile_close, "Volume": np.full(len(dates), 100_000.0)},
            index=dates,
        ),
    }
    fundamentals = {
        sym: {"sector": "Technology", "marketCap": 150_000 * 1e7, "returnOnEquity": 0.20, "trailingPE": 25.0}
        for sym in daily
    }
    monkeypatch.setattr(stock_finder, "load_batch_ohlcv", lambda _symbols: daily)
    monkeypatch.setattr(stock_finder, "fetch_fundamentals_batch", lambda _symbols: fundamentals)

    cons = find_stock_opportunities("Medium-Term", universe=list(daily), risk_profile="Conservative").set_index("Ticker")
    aggr = find_stock_opportunities("Medium-Term", universe=list(daily), risk_profile="Aggressive").set_index("Ticker")

    # Risky stock gets penalized more under Conservative than under Aggressive
    assert cons.loc["RISKY.NS", "Match Score"] < aggr.loc["RISKY.NS", "Match Score"]
    assert cons.loc["STEADY.NS", "Match Score"] > cons.loc["RISKY.NS", "Match Score"]


def test_find_stock_opportunities_cap_and_risk_guardrail_filters(monkeypatch):
    dates = pd.date_range("2025-06-01", periods=80, freq="B")
    steady = np.linspace(100.0, 120.0, len(dates))
    crashy = np.concatenate([np.full(20, 200.0), np.linspace(200.0, 100.0, 30), np.linspace(100.0, 115.0, 30)])

    daily = {
        "BANKLARGE.NS": pd.DataFrame(
            {"Open": steady, "High": steady * 1.01, "Low": steady * 0.99, "Close": steady, "Volume": np.full(len(dates), 2_000_000.0)},
            index=dates,
        ),
        "TECHMID.NS": pd.DataFrame(
            {"Open": steady, "High": steady * 1.01, "Low": steady * 0.99, "Close": steady, "Volume": np.full(len(dates), 2_000_000.0)},
            index=dates,
        ),
        "RISKYSMALL.NS": pd.DataFrame(
            {"Open": crashy, "High": crashy * 1.02, "Low": crashy * 0.98, "Close": crashy, "Volume": np.full(len(dates), 10_000.0)},
            index=dates,
        ),
    }
    fundamentals = {
        "BANKLARGE.NS": {"sector": "Financial Services", "marketCap": 150_000 * 1e7, "returnOnEquity": 0.18, "trailingPE": 18.0, "debtToEquity": 450.0},
        "TECHMID.NS": {"sector": "Technology", "marketCap": 50_000 * 1e7, "returnOnEquity": 0.25, "trailingPE": 30.0, "debtToEquity": 15.0},
        "RISKYSMALL.NS": {"sector": "Industrials", "marketCap": 8_000 * 1e7, "returnOnEquity": 0.12, "trailingPE": 40.0, "debtToEquity": 80.0},
    }
    monkeypatch.setattr(stock_finder, "load_batch_ohlcv", lambda _symbols: daily)
    monkeypatch.setattr(stock_finder, "fetch_fundamentals_batch", lambda _symbols: fundamentals)

    # Financial bank is auto-exempt from max_de=50, while Mid Cap filter selects TECHMID.NS
    mid_only = find_stock_opportunities("Medium-Term", {"cap_tier": "Mid Cap", "max_de": 50.0}, universe=list(daily))
    assert list(mid_only["Ticker"]) == ["TECHMID.NS"]

    bank_exempt = find_stock_opportunities("Medium-Term", {"cap_tier": "Large Cap", "max_de": 50.0}, universe=list(daily))
    assert list(bank_exempt["Ticker"]) == ["BANKLARGE.NS"]

    guarded = find_stock_opportunities(
        "Medium-Term",
        {"max_downside_risk": 60.0, "max_drawdown": 35.0, "min_liquidity_cr": 5.0},
        universe=list(daily),
    )
    assert "RISKYSMALL.NS" not in set(guarded["Ticker"])
    assert {"BANKLARGE.NS", "TECHMID.NS"} <= set(guarded["Ticker"])


