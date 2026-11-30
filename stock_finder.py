"""Reusable market-data and fundamental-scoring foundations for NSE stocks."""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import numpy as np
import pandas as pd
import scipy.signal
import streamlit as st
import yfinance as yf

NSE_UNIVERSE: list[str] = [
    "RELIANCE.NS",
    "TCS.NS",
    "HDFCBANK.NS",
    "ICICIBANK.NS",
    "INFY.NS",
    "ITC.NS",
    "BHARTIARTL.NS",
    "SBIN.NS",
    "LT.NS",
    "HINDUNILVR.NS",
    "BAJFINANCE.NS",
    "KOTAKBANK.NS",
    "HCLTECH.NS",
    "MARUTI.NS",
    "SUNPHARMA.NS",
    "TATAMOTORS.NS",
    "TITAN.NS",
    "ULTRACEMCO.NS",
    "AXISBANK.NS",
    "NTPC.NS",
    "ONGC.NS",
    "ADANIENT.NS",
    "POWERGRID.NS",
    "WIPRO.NS",
    "ASIANPAINT.NS",
    "TATASTEEL.NS",
    "JSWSTEEL.NS",
    "COALINDIA.NS",
    "INDUSINDBK.NS",
    "TECHM.NS",
    "BAJAJFINSV.NS",
    "NESTLEIND.NS",
    "EICHERMOT.NS",
    "DIVISLAB.NS",
    "DRREDDY.NS",
    "CIPLA.NS",
    "APOLLOHOSP.NS",
    "GRASIM.NS",
    "BPCL.NS",
    "HEROMOTOCO.NS",
    "TATACONSUM.NS",
    "UPL.NS",
    "HINDALCO.NS",
    "SBILIFE.NS",
    "HDFCLIFE.NS",
    "M&M.NS",
    "ADANIPORTS.NS",
    "DLF.NS",
    "LTIM.NS",
    "TRENT.NS",
]

_OHLCV_COLUMNS = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
_BATCH_SIZE = 20
_OPPORTUNITY_COLUMNS = [
    "Ticker",
    "Sector",
    "CMP (₹)",
    "Match Score",
    "Fundamental Score",
    "Detected Pattern",
    "Pattern Category",
    "Pattern Confidence (%)",
    "ROE (%)",
    "P/E",
    "Rev Growth (%)",
    "Entry (₹)",
    "Stop Loss (₹)",
    "Target (₹)",
    "Entry / Target (₹)",
    "R:R",
    "conviction_verdict",
    "overlay_geometry",
    "fundamental_strengths",
    "technical_rules",
]
_TERM_WEIGHTS = {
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
_TERM_ALIASES = {
    "short-term-(swing)": "short-term",
    "short-term-/-swing-(2–12-weeks)": "short-term",
    "short-term-/-swing-(2-12-weeks)": "short-term",
    "short-term-(swing-1-12w)": "short-term",
    "short-term-(swing-1-12-weeks)": "short-term",
}


def format_stock_ticker(ticker: str) -> str:
    """Normalize a ticker, adding the NSE suffix when none is specified."""
    formatted = str(ticker or "").strip().upper()
    if not formatted or formatted.startswith("^") or "." in formatted:
        return formatted
    return f"{formatted}.NS"


@st.cache_data(ttl=1800, show_spinner=False)
def _download_batch_cached(symbols: tuple[str, ...]) -> pd.DataFrame:
    try:
        return yf.download(
            tickers=list(symbols),
            period="1y",
            interval="1d",
            group_by="ticker",
            auto_adjust=False,
            progress=False,
            threads=False,
        )
    except Exception:
        return pd.DataFrame()


def _empty_ohlcv() -> pd.DataFrame:
    return pd.DataFrame(columns=_OHLCV_COLUMNS)


def _extract_ticker_frame(
    batch: pd.DataFrame, symbol: str, symbols: tuple[str, ...]
) -> pd.DataFrame:
    if batch is None or batch.empty:
        return _empty_ohlcv()

    frame = batch
    if isinstance(batch.columns, pd.MultiIndex):
        matching_level = next(
            (
                level
                for level in range(batch.columns.nlevels)
                if symbol in batch.columns.get_level_values(level)
            ),
            None,
        )
        if matching_level is not None:
            frame = batch.xs(symbol, axis=1, level=matching_level)
        elif len(symbols) != 1:
            return _empty_ohlcv()
        else:
            frame = batch.copy()
            frame.columns = frame.columns.get_level_values(-1)

    if frame.empty:
        return _empty_ohlcv()
    normalized_columns = {
        str(column).casefold(): column for column in frame.columns
    }
    selected = {
        column: frame[normalized_columns[column.casefold()]]
        for column in _OHLCV_COLUMNS
        if column.casefold() in normalized_columns
    }
    if not selected:
        return _empty_ohlcv()
    result = pd.DataFrame(selected, index=frame.index)
    if isinstance(result.columns, pd.MultiIndex):
        result.columns = result.columns.get_level_values(0)
    return result


def load_batch_ohlcv(symbols: list[str]) -> dict[str, pd.DataFrame]:
    """Load daily OHLCV data in cached yfinance batches of at most 20 symbols."""
    formatted_symbols = list(dict.fromkeys(filter(None, map(format_stock_ticker, symbols))))
    if not formatted_symbols:
        return {}

    results: dict[str, pd.DataFrame] = {}
    with ThreadPoolExecutor(
        max_workers=min(4, (len(formatted_symbols) + _BATCH_SIZE - 1) // _BATCH_SIZE)
    ) as executor:
        futures = {}
        for start in range(0, len(formatted_symbols), _BATCH_SIZE):
            batch_symbols = tuple(formatted_symbols[start : start + _BATCH_SIZE])
            futures[executor.submit(_download_batch_cached, batch_symbols)] = batch_symbols

        for future in as_completed(futures):
            batch_symbols = futures[future]
            try:
                batch = future.result()
            except Exception:
                batch = pd.DataFrame()
            for symbol in batch_symbols:
                results[symbol] = _extract_ticker_frame(batch, symbol, batch_symbols)

    return {symbol: results[symbol] for symbol in formatted_symbols}


@st.cache_data(ttl=900, show_spinner=False)
def _download_intraday_batch_cached(symbols: tuple[str, ...]) -> pd.DataFrame:
    try:
        return yf.download(
            tickers=list(symbols),
            period="5d",
            interval="5m",
            group_by="ticker",
            auto_adjust=False,
            progress=False,
            threads=False,
        )
    except Exception:
        return pd.DataFrame()


def load_batch_intraday_ohlcv(
    symbols: list[str],
) -> dict[str, pd.DataFrame]:
    """Load cached five-minute bars in bounded batches, safely omitting failures."""
    formatted_symbols = list(
        dict.fromkeys(filter(None, map(format_stock_ticker, symbols)))
    )
    if not formatted_symbols:
        return {}

    results: dict[str, pd.DataFrame] = {}
    with ThreadPoolExecutor(
        max_workers=min(4, (len(formatted_symbols) + _BATCH_SIZE - 1) // _BATCH_SIZE)
    ) as executor:
        futures = {}
        for start in range(0, len(formatted_symbols), _BATCH_SIZE):
            batch_symbols = tuple(formatted_symbols[start : start + _BATCH_SIZE])
            futures[
                executor.submit(_download_intraday_batch_cached, batch_symbols)
            ] = batch_symbols

        for future in as_completed(futures):
            batch_symbols = futures[future]
            try:
                batch = future.result()
            except Exception:
                batch = pd.DataFrame()
            for symbol in batch_symbols:
                results[symbol] = _extract_ticker_frame(batch, symbol, batch_symbols)

    return {symbol: results[symbol] for symbol in formatted_symbols}


@st.cache_data(ttl=21600, show_spinner=False)
def _fetch_stock_fundamentals_cached(symbol: str) -> dict[str, Any]:
    try:
        info = yf.Ticker(symbol).info
        return info if isinstance(info, dict) else {}
    except Exception:
        return {}


def fetch_stock_fundamentals(symbol: str) -> dict[str, Any]:
    """Fetch cached yfinance fundamentals, returning an empty mapping on failure."""
    formatted = format_stock_ticker(symbol)
    if not formatted:
        return {}
    return _fetch_stock_fundamentals_cached(formatted)


def fetch_fundamentals_batch(
    symbols: list[str],
) -> dict[str, dict[str, Any]]:
    """Fetch cached fundamentals concurrently, preserving normalized symbol order."""
    formatted_symbols = list(
        dict.fromkeys(filter(None, map(format_stock_ticker, symbols)))
    )
    if not formatted_symbols:
        return {}

    results: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=6) as executor:
        futures = {
            executor.submit(fetch_stock_fundamentals, symbol): symbol
            for symbol in formatted_symbols
        }
        for future in as_completed(futures):
            symbol = futures[future]
            try:
                fundamentals = future.result()
            except Exception:
                fundamentals = {}
            results[symbol] = (
                fundamentals if isinstance(fundamentals, dict) else {}
            )

    return {symbol: results[symbol] for symbol in formatted_symbols}


def _finite_number(info: dict[str, Any], key: str) -> float | None:
    value = info.get(key)
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def score_fundamentals(info: dict[str, Any]) -> dict[str, Any]:
    """Return a normalized 0–100 fundamental score and its component scores."""
    info = info if isinstance(info, dict) else {}

    def normalized_metric(key: str, transform: Any) -> float:
        value = _finite_number(info, key)
        return 50.0 if value is None else float(max(0.0, min(100.0, transform(value))))

    components = {
        "return_on_equity": normalized_metric(
            "returnOnEquity", lambda value: 50 + value * 100
        ),
        "profit_margins": normalized_metric(
            "profitMargins", lambda value: 50 + value * 100
        ),
        "earnings_growth": normalized_metric(
            "earningsGrowth", lambda value: 50 + value * 100
        ),
        "price_to_earnings": normalized_metric(
            "trailingPE",
            lambda value: 0 if value <= 0 else 100 - value * (100 / 60),
        ),
        "price_to_book": normalized_metric(
            "priceToBook", lambda value: 100 - max(0.0, value) * 10
        ),
    }

    sector = str(info.get("sector") or "").casefold()
    debt_exempt = any(term in sector for term in ("financial", "bank", "insurance"))
    debt_ratio = _finite_number(info, "debtToEquity")
    components["debt_to_equity"] = (
        50.0
        if debt_exempt or debt_ratio is None
        else float(max(0.0, min(100.0, 100 - max(0.0, debt_ratio) / 3)))
    )

    weights = {
        "return_on_equity": 0.25,
        "profit_margins": 0.15,
        "earnings_growth": 0.15,
        "price_to_earnings": 0.15,
        "price_to_book": 0.10,
        "debt_to_equity": 0.20,
    }
    fundamental_score = sum(components[key] * weight for key, weight in weights.items())
    return {
        "fundamental_score": round(max(0.0, min(100.0, fundamental_score)), 2),
        "components": components,
        "debt_exempt": debt_exempt,
    }


def detect_chart_patterns(df: pd.DataFrame) -> dict[str, Any]:
    """Detect a bounded bullish chart setup from a daily OHLCV frame."""
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return _neutral_chart_result("Insufficient Data", "Structural fallback")

    frame = df.copy()
    normalized = {
        str(column).strip().casefold(): column for column in frame.columns
    }
    for column_name in ("Open", "High", "Low", "Close", "Adj Close", "Volume"):
        column = normalized.get(column_name.casefold())
        if column is not None:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
            frame[column] = frame[column].replace([np.inf, -np.inf], np.nan)

    close_column = normalized.get("close")
    adj_close_column = normalized.get("adj close")
    usable_close = close_column or adj_close_column
    if usable_close is not None:
        frame = frame.dropna(subset=[usable_close])
    if frame.empty:
        return _neutral_chart_result("Insufficient Data", "Structural fallback")

    complete_ohlc = [
        normalized[column_name.casefold()]
        for column_name in ("Open", "High", "Low", "Close")
        if column_name.casefold() in normalized
    ]
    if len(complete_ohlc) == 4:
        frame = frame.dropna(subset=complete_ohlc)
    if frame.empty:
        return _neutral_chart_result("Insufficient Data", "Structural fallback")

    for column_name in ("Open", "High", "Low", "Close", "Adj Close"):
        column = normalized.get(column_name.casefold())
        if column is not None:
            frame[column] = frame[column].ffill().bfill()

    normalized = {
        str(column).strip().casefold(): column for column in frame.columns
    }

    def series_for(name: str) -> np.ndarray:
        column = normalized.get(name.casefold())
        if column is None:
            return np.array([], dtype=float)
        values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
        values = np.where(np.isfinite(values), values, np.nan)
        return values

    close = series_for("Close")
    high = series_for("High")
    low = series_for("Low")
    open_prices = series_for("Open")
    if close.size == 0:
        close = series_for("Adj Close")

    close = close[np.isfinite(close)]
    if close.size == 0:
        return _neutral_chart_result("Insufficient Data", "Structural fallback")
    if high.size != close.size:
        high = close.copy()
    if low.size != close.size:
        low = close.copy()
    high = np.nan_to_num(high, nan=close)
    low = np.nan_to_num(low, nan=close)
    open_prices = (
        np.nan_to_num(open_prices, nan=close)
        if open_prices.size == close.size
        else close.copy()
    )

    n = len(close)
    previous_close = np.r_[close[0], close[:-1]]
    true_range = np.maximum(
        high - low,
        np.maximum(
            np.abs(high - previous_close),
            np.abs(low - previous_close),
        ),
    )
    atr = float(np.mean(true_range[max(0, n - 14):n]))
    if not math.isfinite(atr) or atr <= 0:
        atr = float(np.mean(np.abs(np.diff(close)))) if n > 1 else 0.0
    atr = max(float(atr), abs(float(np.median(close))) * 1e-6, 1e-9)

    prominence = max(0.5 * atr, abs(float(np.mean(close))) * 1e-6)
    peaks, peak_properties = scipy.signal.find_peaks(
        close, prominence=prominence, distance=6
    )
    troughs, trough_properties = scipy.signal.find_peaks(
        -close, prominence=prominence, distance=6
    )

    candidates: list[dict[str, Any]] = []
    pivot_indices = list(peaks) + list(troughs)
    pivot_points = [
        {"index": int(index), "price": float(close[index]),
         "type": "peak" if index in set(peaks) else "trough"}
        for index in sorted(pivot_indices)
    ]

    resistance = float(np.max(close[-min(n, 20):]))
    support = float(np.min(close[-min(n, 20):]))

    if len(troughs) >= 2:
        trough_pairs: list[tuple[int, int]] = []
        for left_position in range(len(troughs)):
            for right_position in range(left_position + 1, len(troughs)):
                left = int(troughs[left_position])
                right = int(troughs[right_position])
                if right - left < max(5, n // 15):
                    continue
                if n - 1 - right > max(10, n // 4):
                    continue
                left_price = float(close[left])
                right_price = float(close[right])
                tolerance = max(1.5 * atr, 0.03 * max(abs(left_price), abs(right_price)))
                if abs(left_price - right_price) <= tolerance:
                    trough_pairs.append((left, right))
        if trough_pairs:
            left, right = max(
                trough_pairs,
                key=lambda pair: (pair[1] - pair[0], -abs(float(close[pair[0]]) - float(close[pair[1]]))),
            )
            between = peaks[(peaks > left) & (peaks < right)]
            neckline = (
                float(np.max(close[between]))
                if between.size
                else float(max(close[left], close[right]) + 1.5 * atr)
            )
            bottom = min(float(close[left]), float(close[right]))
            if abs(float(close[-1]) - neckline) <= max(2.0 * atr, 0.03 * abs(neckline)):
                entry = max(neckline, float(close[-1]) * 0.995)
                stop = bottom - 0.5 * atr
                target = entry + 2.0 * (entry - stop)
                candidates.append(_pattern_result(
                    "Double Bottom (W Reversal)",
                    "Reversal",
                    88.0,
                    entry,
                    stop,
                    target,
                    pivot_points,
                    resistance=max(neckline, entry),
                    support=bottom,
                    rules=[
                        "two ATR-prominent troughs",
                        "recent trough pair",
                        "current price near neckline",
                        "bounded geometry",
                    ],
                    structure="W-shaped base",
                ))

    if n >= 20:
        first_third = close[:n // 3]
        middle_third = close[n // 3:2 * n // 3]
        recent = close[-n // 3:]
        recent_high = float(np.max(recent))
        recent_low = float(np.min(recent))
        first_low = float(np.min(first_third))
        middle_low = float(np.min(middle_third))
        if (
            recent_high > float(np.max(close[:-n // 3]))
            and middle_low > first_low
            and recent_low > middle_low
            and len(peaks) >= 2
        ):
            entry = recent_high
            stop = recent_low - 0.5 * atr
            target = entry + 1.8 * (entry - stop)
            candidates.append(_pattern_result(
                "Ascending Triangle",
                "Continuation",
                78.0,
                entry,
                stop,
                target,
                pivot_points,
                resistance=recent_high,
                support=recent_low,
                rules=["ascending support", "horizontal or rising resistance", "upward breakout structure"],
                structure="Ascending consolidation",
            ))

    if n >= 30:
        first = close[:n - n // 3]
        recent = close[-n // 3:]
        baseline = float(np.mean(first))
        recent_move = float(np.mean(recent[-max(5, n // 20):]) - np.mean(recent[:max(5, n // 20)]))
        contraction = float(np.std(recent)) < float(np.std(first)) * 0.75
        if baseline > 0 and recent_move > 0 and contraction:
            entry = float(np.max(recent))
            stop = float(np.min(recent)) - 0.5 * atr
            target = entry + 1.8 * (entry - stop)
            candidates.append(_pattern_result(
                "Bull Flag / VCP",
                "Continuation",
                74.0,
                entry,
                stop,
                target,
                pivot_points,
                resistance=entry,
                support=float(np.min(recent)),
                rules=["prior advance", "lower volatility contraction", "recent upward bias"],
                structure="Volatility contraction",
            ))

    if n >= 50:
        short_window = min(20, n)
        long_window = min(50, n)
        short_ma = np.convolve(close, np.ones(short_window) / short_window, mode="valid")
        long_ma = np.convolve(close, np.ones(long_window) / long_window, mode="valid")
        if short_ma.size and long_ma.size:
            short_last = short_ma[-1]
            long_start = long_ma[-1]
            short_previous = short_ma[-2] if short_ma.size >= 2 else short_last
            long_previous = long_ma[-2] if long_ma.size >= 2 else long_start
            if short_previous <= long_previous and short_last > long_start:
                entry = float(close[-1])
                stop = entry - 1.5 * atr
                target = entry + 2.0 * (entry - stop)
                candidates.append(_pattern_result(
                    "Golden Cross",
                    "Trend",
                    72.0,
                    entry,
                    stop,
                    target,
                    pivot_points,
                    resistance=entry + atr,
                    support=entry - 1.5 * atr,
                    rules=["short average crossed above long average", "positive trend structure"],
                    structure="MA crossover",
                ))

    if n >= 20:
        support = float(np.mean(close[-20:-5])) - float(np.std(close[-20:-5]))
        current = float(close[-1])
        recent_range = float(np.max(close[-20:]) - np.min(close[-20:]))
        if (
            recent_range > 1.5 * atr
            and current >= support
            and current <= support + 2.0 * atr
        ):
            entry = current
            stop = support - 0.5 * atr
            target = entry + 1.5 * (entry - stop)
            candidates.append(_pattern_result(
                "Support Pullback",
                "Pullback",
                68.0,
                entry,
                stop,
                target,
                pivot_points,
                resistance=float(np.max(close[-20:])),
                support=support,
                rules=["price near structural support", "pullback retained", "positive risk geometry"],
                structure="Support retest",
            ))

    if candidates:
        return max(candidates, key=lambda candidate: float(candidate["confidence_score"]))

    if n >= 5:
        recent = close[-min(20, n):]
        slope = float((recent[-1] - recent[0]) / max(1, len(recent) - 1))
        spread = float(np.max(recent) - np.min(recent))
        if abs(slope) <= max(0.15 * atr, spread / max(20, len(recent))):
            return _neutral_chart_result(
                "Flat Range",
                "Structural fallback",
                atr=atr,
                current=float(close[-1]),
                support=float(np.min(recent)),
                resistance=float(np.max(recent)),
                pivot_points=pivot_points,
            )
        if slope < 0:
            return _neutral_chart_result(
                "Downtrend",
                "Structural fallback",
                atr=atr,
                current=float(close[-1]),
                support=float(np.min(recent)),
                resistance=float(np.max(recent)),
                pivot_points=pivot_points,
            )
        return _neutral_chart_result(
            "Uptrend",
            "Structural fallback",
            atr=atr,
            current=float(close[-1]),
            support=float(np.min(recent)),
            resistance=float(np.max(recent)),
            pivot_points=pivot_points,
        )

    return _neutral_chart_result("Insufficient Data", "Structural fallback")


def _pattern_result(
    name: str,
    category: str,
    confidence: float,
    entry: float,
    stop: float,
    target: float,
    pivot_points: list[dict[str, Any]],
    *,
    resistance: float,
    support: float,
    rules: list[str],
    structure: str,
) -> dict[str, Any]:
    entry = _finite_positive(entry)
    stop = _finite_positive(stop)
    target = _finite_positive(target)
    risk = abs(entry - stop)
    if risk <= 1e-9:
        risk = max(entry * 1e-6, 1e-9)
    reward = abs(target - entry)
    return {
        "pattern_name": name,
        "pattern_category": category,
        "confidence_score": round(max(0.0, min(100.0, confidence)), 2),
        "entry": entry,
        "stop_loss": stop,
        "target": target,
        "risk_reward_ratio": round(max(0.0, reward / risk), 4),
        "overlay_geometry": {
            "pivot_points": pivot_points,
            "resistance_line": {
                "start": resistance,
                "end": resistance,
                "price": _finite_positive(resistance),
            },
            "support_line": {
                "start": support,
                "end": support,
                "price": _finite_positive(support),
            },
        },
        "rules_triggered": rules,
        "structure_label": structure,
    }


def _finite_positive(value: float) -> float:
    number = float(value)
    if not math.isfinite(number):
        number = 1.0
    return float(max(number, 1e-9))


def _neutral_chart_result(
    name: str,
    category: str,
    *,
    atr: float | None = None,
    current: float | None = None,
    support: float | None = None,
    resistance: float | None = None,
    pivot_points: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    current = _finite_positive(current if current is not None else 1.0)
    atr = _finite_positive(atr if atr is not None else max(current * 0.01, 1e-9))
    support = _finite_positive(support if support is not None else current - atr)
    resistance = _finite_positive(resistance if resistance is not None else current + atr)
    return _pattern_result(
        name,
        category,
        35.0,
        current,
        max(1e-9, support - 0.5 * atr),
        current + 1.0 * atr,
        pivot_points or [],
        resistance=resistance,
        support=support,
        rules=["insufficient or no confirmed continuation pattern"],
        structure="Structural fallback",
    )


def _opportunity_score_value(value: Any, default: float = 50.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _intraday_technical_score(frame: pd.DataFrame) -> tuple[float, list[str]]:
    """Score five-minute VWAP, relative volume, and RSI signals defensively."""
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        return 50.0, ["Intraday data unavailable; neutral technical score"]

    if isinstance(frame.index, pd.DatetimeIndex):
        try:
            latest_session = frame.index[-1].date()
            frame = frame.loc[frame.index.date == latest_session]
        except (AttributeError, TypeError):
            pass
    columns = {str(column).strip().casefold(): column for column in frame.columns}

    required = ("close", "high", "low", "volume")
    if any(name not in columns for name in required):
        return 50.0, ["Intraday data unavailable; neutral technical score"]
    bars = pd.DataFrame(
        {
            name: pd.to_numeric(frame[columns[name]], errors="coerce")
            for name in required
        },
        index=frame.index,
    ).replace([np.inf, -np.inf], np.nan).dropna()
    if bars.empty:
        return 50.0, ["Intraday data unavailable; neutral technical score"]
    close, high, low, volume = (
        bars[name].to_numpy(dtype=float) for name in required
    )
    valid_volume = np.maximum(volume, 0.0)
    current = float(close[-1])

    typical = (high + low + close) / 3.0
    total_volume = float(np.sum(valid_volume))
    vwap = (
        float(np.sum(typical * valid_volume) / total_volume)
        if total_volume > 0
        else current
    )
    vwap_score = float(
        np.clip(50.0 + ((current - vwap) / max(abs(vwap), 1e-9)) * 2000.0, 0, 100)
    )

    changes = np.diff(close)
    recent_changes = changes[-14:]
    gains = np.maximum(recent_changes, 0.0)
    losses = np.maximum(-recent_changes, 0.0)
    average_gain = float(np.mean(gains)) if gains.size else 0.0
    average_loss = float(np.mean(losses)) if losses.size else 0.0
    if average_loss == 0:
        rsi = 100.0 if average_gain > 0 else 50.0
    else:
        rsi = 100.0 - 100.0 / (1.0 + average_gain / average_loss)
    rsi_score = float(np.clip(100.0 - abs(rsi - 62.0) * 1.5, 0, 100))

    baseline_volume = valid_volume[-21:-1]
    if baseline_volume.size == 0:
        baseline_volume = valid_volume[:-1]
    average_volume = float(np.mean(baseline_volume)) if baseline_volume.size else 0.0
    rvol = (
        float(valid_volume[-1] / average_volume)
        if average_volume > 0
        else 1.0
    )
    rvol_score = float(np.clip(50.0 + (rvol - 1.0) * 25.0, 0, 100))

    rules = [
        "Price above VWAP" if current >= vwap else "Price below VWAP",
        f"RVOL {rvol:.2f}x",
        f"RSI(14) {rsi:.1f}",
    ]
    return round(0.4 * vwap_score + 0.3 * rvol_score + 0.3 * rsi_score, 2), rules


def find_stock_opportunities(
    investment_term: str,
    filters: dict[str, Any] | None = None,
    universe: list[str] | None = None,
) -> pd.DataFrame:
    """Rank NSE opportunities using a term-specific blend of fundamentals and setups."""
    term = str(investment_term or "").strip().casefold().replace("_", "-")
    term = "-".join(term.split())
    term = _TERM_ALIASES.get(term, term)
    if term not in _TERM_WEIGHTS:
        raise ValueError(
            "investment_term must be Intraday, Short-Term, Medium-Term, or Long-Term"
        )

    symbols = list(
        dict.fromkeys(
            filter(
                None,
                map(
                    format_stock_ticker,
                    NSE_UNIVERSE if universe is None else universe,
                ),
            )
        )
    )
    if not symbols:
        return pd.DataFrame(columns=_OPPORTUNITY_COLUMNS)

    try:
        daily_data = load_batch_ohlcv(symbols)
    except Exception:
        daily_data = {}
    if not isinstance(daily_data, dict):
        daily_data = {}
    try:
        fundamentals_data = fetch_fundamentals_batch(symbols)
    except Exception:
        fundamentals_data = {}
    if not isinstance(fundamentals_data, dict):
        fundamentals_data = {}
    intraday_data: dict[str, pd.DataFrame] = {}
    if term == "intraday":
        try:
            intraday_data = load_batch_intraday_ohlcv(symbols)
        except Exception:
            intraday_data = {}
    if not isinstance(intraday_data, dict):
        intraday_data = {}

    filters = filters if isinstance(filters, dict) else {}
    sector_filter = filters.get("sector")
    pattern_filter = filters.get("pattern", filters.get("required_pattern"))
    minimum_score = _opportunity_score_value(
        filters.get("min_match_score", filters.get("min_score", 0.0)),
        default=0.0,
    )
    if isinstance(sector_filter, str):
        sector_filter = [sector_filter]
    accepted_sectors = (
        {str(value).strip().casefold() for value in sector_filter}
        if isinstance(sector_filter, (list, tuple, set))
        else set()
    )
    if isinstance(pattern_filter, str):
        pattern_filter = [pattern_filter]
    accepted_patterns = (
        [str(value).strip().casefold() for value in pattern_filter if str(value).strip()]
        if isinstance(pattern_filter, (list, tuple, set))
        else []
    )

    rows: list[dict[str, Any]] = []
    weights = _TERM_WEIGHTS[term]
    for symbol in symbols:
        info = fundamentals_data.get(symbol, {})
        info = info if isinstance(info, dict) else {}
        daily = daily_data.get(symbol, _empty_ohlcv())
        if not isinstance(daily, pd.DataFrame):
            daily = _empty_ohlcv()

        try:
            pattern = detect_chart_patterns(daily)
        except Exception:
            pattern = _neutral_chart_result("Insufficient Data", "Structural fallback")
        if not isinstance(pattern, dict):
            pattern = _neutral_chart_result("Insufficient Data", "Structural fallback")

        close_column = next(
            (
                column
                for column in daily.columns
                if str(column).strip().casefold() == "close"
            ),
            None,
        )
        current_price = None
        if close_column is not None and not daily.empty:
            closes = pd.to_numeric(daily[close_column], errors="coerce").dropna()
            if not closes.empty:
                close_price = float(closes.iloc[-1])
                if math.isfinite(close_price) and close_price > 0:
                    current_price = close_price
        if current_price is None:
            for key in ("currentPrice", "regularMarketPrice", "previousClose"):
                current_price = _finite_number(info, key)
                if current_price is not None and current_price > 0:
                    break
                current_price = None
        if current_price is None or current_price <= 0:
            continue

        fundamental = score_fundamentals(info)
        fundamental_score = float(fundamental["fundamental_score"])
        confidence = float(
            np.clip(
                _opportunity_score_value(pattern.get("confidence_score"), 35.0),
                0.0,
                100.0,
            )
        )
        risk_reward = max(
            0.0,
            _opportunity_score_value(pattern.get("risk_reward_ratio"), 0.0),
        )
        growth = _finite_number(info, "revenueGrowth")
        if growth is None:
            growth = _finite_number(info, "earningsGrowth")
        if term == "intraday":
            intraday_frame = intraday_data.get(symbol)
            if not isinstance(intraday_frame, pd.DataFrame) or intraday_frame.empty:
                technical_score = 50.0
                technical_rules = [
                    "Intraday data unavailable; neutral technical score"
                ]
            else:
                technical_score, technical_rules = _intraday_technical_score(
                    intraday_frame
                )
        else:
            technical_score = confidence
            technical_rules = list(pattern.get("rules_triggered") or [])
            if not technical_rules:
                technical_rules = ["Pattern confidence used as technical signal"]

        risk_reward_score = float(np.clip(risk_reward, 0.0, 5.0) * 20.0)
        match_score = round(
            fundamental_score * weights["fundamental"]
            + technical_score * weights["technical"]
            + risk_reward_score * weights["risk_reward"],
            2,
        )

        sector = str(info.get("sector") or "Unknown")
        detected_pattern = str(pattern.get("pattern_name") or "Insufficient Data")
        pattern_category = str(pattern.get("pattern_category") or "Other")
        if accepted_sectors and sector.strip().casefold() not in accepted_sectors:
            continue
        if accepted_patterns and not any(
            requested == pattern_category.casefold()
            or requested in detected_pattern.casefold()
            for requested in accepted_patterns
        ):
            continue
        if match_score < minimum_score:
            continue

        roe = _finite_number(info, "returnOnEquity")
        pe = _finite_number(info, "trailingPE")
        strengths = [
            label.replace("_", " ").title()
            for label, score in fundamental.get("components", {}).items()
            if _opportunity_score_value(score, 50.0) >= 65.0
        ]
        entry = _opportunity_score_value(pattern.get("entry"), current_price)
        stop_loss = _opportunity_score_value(pattern.get("stop_loss"), entry)
        target = _opportunity_score_value(pattern.get("target"), current_price)
        verdict = (
            "Strong Buy"
            if match_score >= 80
            else "Buy"
            if match_score >= 65
            else "Watch"
            if match_score >= 50
            else "Avoid"
        )
        rows.append(
            {
                "Ticker": symbol,
                "Sector": sector,
                "CMP (₹)": round(current_price, 2),
                "Match Score": match_score,
                "Fundamental Score": fundamental_score,
                "Detected Pattern": detected_pattern,
                "Pattern Category": pattern_category,
                "Pattern Confidence (%)": round(confidence, 2),
                "ROE (%)": round(roe * 100.0, 2) if roe is not None else np.nan,
                "P/E": round(pe, 2) if pe is not None else np.nan,
                "Rev Growth (%)": (
                    round(growth * 100.0, 2) if growth is not None else np.nan
                ),
                "Entry (₹)": entry,
                "Stop Loss (₹)": stop_loss,
                "Target (₹)": target,
                "Entry / Target (₹)": f"₹{entry:,.2f} / ₹{target:,.2f}",
                "R:R": round(risk_reward, 2),
                "conviction_verdict": verdict,
                "overlay_geometry": pattern.get("overlay_geometry") or {},
                "fundamental_strengths": strengths,
                "technical_rules": technical_rules,
            }
        )

    if not rows:
        return pd.DataFrame(columns=_OPPORTUNITY_COLUMNS)
    return (
        pd.DataFrame(rows, columns=_OPPORTUNITY_COLUMNS)
        .sort_values(["Match Score", "Ticker"], ascending=[False, True], kind="mergesort")
        .reset_index(drop=True)
    )
