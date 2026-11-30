"""Reusable market-data and fundamental-scoring foundations for NSE stocks."""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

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
