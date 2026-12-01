"""All-cap NSE market-data, downside-risk, and opportunity-ranking engine."""

from __future__ import annotations

import io
import math
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import numpy as np
import pandas as pd
import requests
import scipy.signal
import streamlit as st
import yfinance as yf

CURATED_LARGE_CAP: list[str] = [
    "RELIANCE.NS",
    "HDFCBANK.NS",
    "BHARTIARTL.NS",
    "TCS.NS",
    "ICICIBANK.NS",
    "SBIN.NS",
    "INFY.NS",
    "BAJFINANCE.NS",
    "LT.NS",
    "SUNPHARMA.NS",
    "ITC.NS",
    "M&M.NS",
    "MARUTI.NS",
    "TITAN.NS",
    "NTPC.NS",
    "ULTRACEMCO.NS",
    "HAL.NS",
    "BEL.NS",
    "AXISBANK.NS",
    "KOTAKBANK.NS",
    "HCLTECH.NS",
    "TRENT.NS",
    "POWERGRID.NS",
    "DMART.NS",
    "CIPLA.NS",
    "BHEL.NS",
    "BSE.NS",
    "JINDALSTEL.NS",
    "PIDILITIND.NS",
    "BAJAJ-AUTO.NS",
]

CURATED_MID_CAP: list[str] = [
    "PERSISTENT.NS",
    "COFORGE.NS",
    "CUMMINSIND.NS",
    "DIXON.NS",
    "POLYCAB.NS",
    "FEDERALBNK.NS",
    "INDHOTEL.NS",
    "MAXHEALTH.NS",
    "LUPIN.NS",
    "AUROPHARMA.NS",
    "OBEROIRLTY.NS",
    "PRESTIGE.NS",
    "ASHOKLEY.NS",
    "SUPREMEIND.NS",
    "ASTRAL.NS",
    "BALKRISIND.NS",
    "JKCEMENT.NS",
    "THERMAX.NS",
    "CONCOR.NS",
    "IREDA.NS",
    "HUDCO.NS",
    "SONACOMS.NS",
    "MUTHOOTFIN.NS",
    "KPITTECH.NS",
    "TATAELXSI.NS",
    "ESCORTS.NS",
    "VOLTAS.NS",
    "FORTIS.NS",
    "MPHASIS.NS",
    "SUNDARMFIN.NS",
]

CURATED_SMALL_CAP: list[str] = [
    "CRAFTSMAN.NS",
    "CYIENT.NS",
    "RATNAMANI.NS",
    "GRSE.NS",
    "JBCHEPHARM.NS",
    "KPRMILL.NS",
    "KAYNES.NS",
    "DATAPATTNS.NS",
    "TEJASNET.NS",
    "CAMS.NS",
    "CDSL.NS",
    "MCX.NS",
    "ANGELONE.NS",
    "IEX.NS",
    "KFINTECH.NS",
    "NBCC.NS",
    "HFCL.NS",
    "KARURVYSYA.NS",
    "CUB.NS",
    "MANAPPURAM.NS",
    "NATCOPHARM.NS",
    "GRANULES.NS",
    "LAURUSLABS.NS",
    "RADICO.NS",
    "AMBER.NS",
    "BLUEDART.NS",
    "CHALET.NS",
    "BIKAJI.NS",
    "CENTURYPLY.NS",
    "DEEPAKNTR.NS",
]

NSE_UNIVERSE: list[str] = [
    *CURATED_LARGE_CAP,
    *CURATED_MID_CAP,
    *CURATED_SMALL_CAP,
]

CURATED_ALL_CAP_UNIVERSE: dict[str, dict[str, str]] = {
    **{ticker: {"cap_bucket": "Large Cap", "industry": "Unknown"} for ticker in CURATED_LARGE_CAP},
    **{ticker: {"cap_bucket": "Mid Cap", "industry": "Unknown"} for ticker in CURATED_MID_CAP},
    **{ticker: {"cap_bucket": "Small Cap", "industry": "Unknown"} for ticker in CURATED_SMALL_CAP},
}

_NIFTY_CONSTITUENT_URLS: tuple[tuple[str, str], ...] = (
    ("Large Cap", "https://www.niftyindices.com/IndexConstituent/ind_nifty100list.csv"),
    ("Mid Cap", "https://www.niftyindices.com/IndexConstituent/ind_niftymidcap150list.csv"),
    ("Small Cap", "https://www.niftyindices.com/IndexConstituent/ind_niftysmallcap250list.csv"),
)

_NIFTY_REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/csv,application/xhtml+xml,*/*;q=0.8",
}

_CAP_TIER_PRIORITY = {"Large Cap": 0, "Mid Cap": 1, "Small Cap": 2}
_CAP_POSITION_LIMITS = {"Large Cap": 10.0, "Mid Cap": 6.0, "Small Cap": 4.0}
_RISK_PROFILE_SAFETY_WEIGHTS = {
    "conservative": 0.25,
    "balanced": 0.20,
    "custom": 0.20,
    "aggressive": 0.15,
}
_AMFI_LARGE_CAP_CR = 106_300.0
_AMFI_MID_CAP_CR = 33_500.0

_OHLCV_COLUMNS = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
_BATCH_SIZE = 20
_STAGE1_BATCH_SIZE = 25
_BENCHMARK_SYMBOL = "^NSEI"

_OPPORTUNITY_COLUMNS = [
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
    "95% Mo. VaR (%)",
    "95% Mo. CVaR (%)",
    "Downside Dev (%)",
    "Sortino",
    "Downside Beta",
    "SL Risk (%)",
    "Daily Liq (₹ Cr)",
    "Liquidity Caution",
    "Max Alloc (%)",
    "opportunity_score",
    "base_match_score",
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


def _curated_universe_frame(source: str = "curated") -> pd.DataFrame:
    rows = [
        {
            "ticker": ticker,
            "industry": meta["industry"],
            "cap_bucket": meta["cap_bucket"],
            "source": source,
        }
        for ticker, meta in CURATED_ALL_CAP_UNIVERSE.items()
    ]
    return pd.DataFrame(rows, columns=["ticker", "industry", "cap_bucket", "source"])


@st.cache_data(ttl=604800, persist="disk", show_spinner=False)
def _fetch_official_constituents_cached() -> pd.DataFrame:
    """Download and deduplicate official NSE Large, Mid, and Small Cap CSV lists."""
    records: dict[str, dict[str, str]] = {}
    for cap_bucket, url in _NIFTY_CONSTITUENT_URLS:
        response = requests.get(url, headers=_NIFTY_REQUEST_HEADERS, timeout=5)
        if hasattr(response, "raise_for_status"):
            response.raise_for_status()
        text = getattr(response, "text", "") or ""
        if "<html" in text[:300].casefold() or "," not in text:
            continue
        frame = pd.read_csv(io.StringIO(text))
        col_map = {str(col).strip().casefold(): col for col in frame.columns}
        symbol_col = col_map.get("symbol")
        industry_col = col_map.get("industry")
        if symbol_col is None:
            continue
        for _, row in frame.iterrows():
            raw_symbol = str(row.get(symbol_col) or "").strip().upper()
            if not raw_symbol or raw_symbol.startswith("DUMMY") or raw_symbol == "NAN":
                continue
            ticker = format_stock_ticker(raw_symbol)
            if not ticker:
                continue
            industry = (
                str(row.get(industry_col) or "Unknown").strip()
                if industry_col is not None
                else "Unknown"
            ) or "Unknown"
            existing = records.get(ticker)
            if existing is None or (
                _CAP_TIER_PRIORITY[cap_bucket]
                < _CAP_TIER_PRIORITY[existing["cap_bucket"]]
            ):
                records[ticker] = {
                    "ticker": ticker,
                    "industry": industry,
                    "cap_bucket": cap_bucket,
                    "source": "niftyindices",
                }

    if not records:
        raise RuntimeError("Official NSE constituent CSVs returned no symbols")
    return pd.DataFrame(
        list(records.values()),
        columns=["ticker", "industry", "cap_bucket", "source"],
    )


def get_all_cap_universe(mode: str = "curated") -> pd.DataFrame:
    """Return the multi-cap NSE stock universe for curated or extended deep-scan modes."""
    normalized = str(mode or "curated").strip().casefold()
    if any(token in normalized for token in ("extended", "500", "deep")):
        try:
            official = _fetch_official_constituents_cached()
            if isinstance(official, pd.DataFrame) and not official.empty:
                return official.copy()
        except Exception:
            return _curated_universe_frame(source="curated_fallback")
    return _curated_universe_frame(source="curated")


def classify_amfi_cap_tier(
    market_cap_inr: Any,
    fallback_tier: str = "Small Cap",
) -> tuple[str, float]:
    """Classify a stock using July 2026 AMFI/SEBI market-cap cutoffs (in ₹ Cr)."""
    fallback = (
        fallback_tier
        if fallback_tier in _CAP_TIER_PRIORITY
        else "Small Cap"
    )
    if isinstance(market_cap_inr, bool):
        return fallback, np.nan
    try:
        cap_val = float(market_cap_inr)
    except (TypeError, ValueError):
        return fallback, np.nan
    if not math.isfinite(cap_val) or cap_val <= 0:
        return fallback, np.nan

    cap_cr = cap_val / 1e7
    if cap_cr >= _AMFI_LARGE_CAP_CR:
        return "Large Cap", round(cap_cr, 2)
    if cap_cr >= _AMFI_MID_CAP_CR:
        return "Mid Cap", round(cap_cr, 2)
    return "Small Cap", round(cap_cr, 2)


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


@st.cache_data(ttl=1800, persist="disk", show_spinner=False)
def _download_stage1_batch_cached(symbols: tuple[str, ...]) -> pd.DataFrame:
    return yf.download(
        tickers=list(symbols),
        period="1y",
        interval="1d",
        group_by="ticker",
        auto_adjust=True,
        progress=False,
        threads=True,
    )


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


_DEFAULT_LOAD_BATCH_OHLCV = load_batch_ohlcv


def load_stage1_ohlcv(
    symbols: list[str],
    include_benchmark: bool = True,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Load 1Y daily OHLCV (plus ^NSEI benchmark) in disk-cached 25-ticker chunks."""
    formatted_symbols = list(
        dict.fromkeys(filter(None, map(format_stock_ticker, symbols)))
    )
    if not formatted_symbols:
        return {}, _empty_ohlcv()

    download_list = list(formatted_symbols)
    if include_benchmark and _BENCHMARK_SYMBOL not in download_list:
        download_list.append(_BENCHMARK_SYMBOL)

    results: dict[str, pd.DataFrame] = {}
    chunk_count = (len(download_list) + _STAGE1_BATCH_SIZE - 1) // _STAGE1_BATCH_SIZE
    with ThreadPoolExecutor(max_workers=min(4, max(1, chunk_count))) as executor:
        futures = {}
        for start in range(0, len(download_list), _STAGE1_BATCH_SIZE):
            batch_symbols = tuple(download_list[start : start + _STAGE1_BATCH_SIZE])
            futures[
                executor.submit(_download_stage1_batch_cached, batch_symbols)
            ] = batch_symbols

        for future in as_completed(futures):
            batch_symbols = futures[future]
            try:
                batch = future.result()
            except Exception:
                batch = pd.DataFrame()
            for symbol in batch_symbols:
                results[symbol] = _extract_ticker_frame(batch, symbol, batch_symbols)

    benchmark_df = results.get(_BENCHMARK_SYMBOL, _empty_ohlcv())
    stock_frames = {symbol: results.get(symbol, _empty_ohlcv()) for symbol in formatted_symbols}
    return stock_frames, benchmark_df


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


@st.cache_data(ttl=21600, persist="disk", show_spinner=False)
def _fetch_stock_fundamentals_cached(symbol: str) -> dict[str, Any]:
    info = yf.Ticker(symbol).info
    if not isinstance(info, dict) or not info:
        raise RuntimeError(f"Empty fundamentals response for {symbol}")
    return info


def fetch_stock_fundamentals(symbol: str) -> dict[str, Any]:
    """Fetch disk-cached yfinance fundamentals, returning {} cleanly on failure."""
    formatted = format_stock_ticker(symbol)
    if not formatted:
        return {}
    try:
        info = _fetch_stock_fundamentals_cached(formatted)
        return info if isinstance(info, dict) else {}
    except Exception:
        return {}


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


def _extract_clean_close_and_volume(
    df: pd.DataFrame | None,
) -> tuple[pd.Series, pd.Series, float]:
    """Return aligned clean positive Close series, Volume series, and 14-day ATR."""
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return pd.Series(dtype=float), pd.Series(dtype=float), 0.0

    col_map = {str(col).strip().casefold(): col for col in df.columns}
    close_col = col_map.get("close") or col_map.get("adj close")
    if close_col is None:
        return pd.Series(dtype=float), pd.Series(dtype=float), 0.0

    close = pd.to_numeric(df[close_col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    valid = close.notna() & (close > 0)
    close = close.loc[valid]
    if close.empty:
        return pd.Series(dtype=float), pd.Series(dtype=float), 0.0

    idx = close.index
    if isinstance(idx, pd.DatetimeIndex):
        norm_idx = idx.tz_localize(None).normalize() if idx.tz is not None else idx.normalize()
    else:
        norm_idx = idx

    high_col = col_map.get("high")
    low_col = col_map.get("low")
    vol_col = col_map.get("volume")

    high = (
        pd.to_numeric(df.loc[valid, high_col], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(close)
        if high_col is not None
        else close.copy()
    )
    low = (
        pd.to_numeric(df.loc[valid, low_col], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(close)
        if low_col is not None
        else close.copy()
    )
    volume = (
        pd.to_numeric(df.loc[valid, vol_col], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(lower=0.0)
        if vol_col is not None
        else pd.Series(0.0, index=close.index)
    )

    frame = pd.DataFrame(
        {"Close": close.to_numpy(dtype=float), "High": high.to_numpy(dtype=float), "Low": low.to_numpy(dtype=float), "Volume": volume.to_numpy(dtype=float)},
        index=norm_idx,
    )
    frame = frame.loc[~frame.index.duplicated(keep="last")].sort_index().tail(252)

    c_arr = frame["Close"].to_numpy(dtype=float)
    h_arr = frame["High"].to_numpy(dtype=float)
    l_arr = frame["Low"].to_numpy(dtype=float)
    prev_c = np.r_[c_arr[0], c_arr[:-1]]
    tr = np.maximum(h_arr - l_arr, np.maximum(np.abs(h_arr - prev_c), np.abs(l_arr - prev_c)))
    atr = float(np.mean(tr[max(0, len(c_arr) - 14) :]))
    if not math.isfinite(atr) or atr <= 0:
        atr = float(np.mean(np.abs(np.diff(c_arr)))) if len(c_arr) > 1 else float(c_arr[-1] * 0.02)
    return frame["Close"], frame["Volume"], max(atr, 1e-6)


def _risk_tier_from_score(score: float) -> str:
    if score < 35.0:
        return "Low Risk"
    if score < 58.0:
        return "Moderate Risk"
    if score < 78.0:
        return "High Risk"
    return "Extreme Risk"


def _format_downside_risk_label(tier: str, score: float) -> str:
    prefix = "▲" if tier == "Low Risk" else ("●" if tier == "Moderate Risk" else "▼")
    short_tier = tier.replace(" Risk", "")
    return f"{prefix} {short_tier} ({score:.1f})"


def _risk_budgeted_position_size(
    stop_loss_risk_pct: float,
    cap_tier: str,
    risk_tier: str,
    target_portfolio_risk_pct: float = 0.6,
) -> float:
    raw_pct = (target_portfolio_risk_pct / max(float(stop_loss_risk_pct), 5.0)) * 100.0
    cap_limit = _CAP_POSITION_LIMITS.get(cap_tier, 6.0)
    if risk_tier == "Extreme Risk":
        cap_limit = min(cap_limit, 2.0)
    return round(float(max(0.5, min(raw_pct, cap_limit))), 2)


def compute_downside_risk(
    stock_df: pd.DataFrame,
    benchmark_df: pd.DataFrame | None = None,
    *,
    entry_price: float | None = None,
    stop_loss: float | None = None,
    atr_value: float | None = None,
    cap_tier: str = "Large Cap",
    rf_annual: float = 0.068,
    target_portfolio_risk_pct: float = 0.6,
) -> dict[str, Any]:
    """Compute institutional downside risk metrics, composite risk score, and position size."""
    close, volume, computed_atr = _extract_clean_close_and_volume(stock_df)
    bench_close, _, _ = _extract_clean_close_and_volume(benchmark_df)

    if close.size < 2:
        sl_risk_pct = 5.0
        risk_tier = "Moderate Risk"
        risk_score = 50.0
        return {
            "max_drawdown_pct": 0.0,
            "downside_vol_pct": 0.0,
            "sortino_ratio": 0.0,
            "var_95_monthly_pct": 0.0,
            "cvar_95_monthly_pct": 0.0,
            "downside_beta": 1.0,
            "stop_loss_risk_pct": sl_risk_pct,
            "avg_daily_turnover_cr": 0.0,
            "liquidity_caution": True,
            "downside_risk_score": risk_score,
            "risk_tier": risk_tier,
            "downside_risk_label": _format_downside_risk_label(risk_tier, risk_score),
            "max_position_pct": _risk_budgeted_position_size(
                sl_risk_pct, cap_tier, risk_tier, target_portfolio_risk_pct
            ),
        }

    daily_ret = close.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    cummax = close.cummax()
    drawdown = (close - cummax) / cummax
    max_drawdown_pct = round(float(abs(drawdown.min()) * 100.0), 2)

    daily_rf = (1.0 + rf_annual) ** (1.0 / 252.0) - 1.0
    ret_arr = daily_ret.to_numpy(dtype=float)
    downside_diff = np.minimum(0.0, ret_arr - daily_rf)
    downside_dev_annual = float(np.sqrt(np.mean(downside_diff**2)) * math.sqrt(252.0))
    downside_vol_pct = round(downside_dev_annual * 100.0, 2)

    elapsed_years = max(len(ret_arr) / 252.0, 1.0 / 252.0)
    total_growth = float(close.iloc[-1] / close.iloc[0])
    ann_return = total_growth ** (1.0 / elapsed_years) - 1.0 if total_growth > 0 else 0.0
    if downside_dev_annual > 1e-12:
        sortino_ratio = round(
            float(np.clip((ann_return - rf_annual) / downside_dev_annual, -10.0, 20.0)),
            2,
        )
    else:
        sortino_ratio = 3.0 if ann_return > rf_annual else 0.0

    q5 = float(np.percentile(ret_arr, 5))
    tail = ret_arr[ret_arr <= q5]
    es_daily = float(np.mean(tail)) if tail.size > 0 else q5
    var_95_monthly_pct = round(float(max(0.0, -q5) * math.sqrt(21.0) * 100.0), 2)
    cvar_95_monthly_pct = round(float(max(0.0, -es_daily) * math.sqrt(21.0) * 100.0), 2)

    downside_beta = 1.0
    if bench_close.size >= 6:
        bench_ret = bench_close.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
        aligned = pd.concat({"stock": daily_ret, "bench": bench_ret}, axis=1).dropna()
        down_days = aligned.loc[aligned["bench"] < 0]
        if len(down_days) >= 5:
            bench_var = float(down_days["bench"].var(ddof=1))
            if math.isfinite(bench_var) and bench_var > 1e-12:
                cov = float(down_days["stock"].cov(down_days["bench"]))
                if math.isfinite(cov):
                    downside_beta = round(float(np.clip(cov / bench_var, -2.0, 5.0)), 2)

    cmp_price = float(close.iloc[-1])
    atr_to_use = (
        float(atr_value)
        if atr_value is not None and math.isfinite(float(atr_value)) and float(atr_value) > 0
        else computed_atr
    )
    if (
        stop_loss is not None
        and math.isfinite(float(stop_loss))
        and 0.0 < float(stop_loss) < cmp_price
    ):
        sl_risk_pct = ((cmp_price - float(stop_loss)) / cmp_price) * 100.0
    elif (
        entry_price is not None
        and stop_loss is not None
        and math.isfinite(float(entry_price))
        and math.isfinite(float(stop_loss))
        and 0.0 < float(stop_loss) < float(entry_price)
    ):
        sl_risk_pct = ((float(entry_price) - float(stop_loss)) / float(entry_price)) * 100.0
    else:
        sl_risk_pct = (2.0 * atr_to_use / cmp_price) * 100.0
    stop_loss_risk_pct = round(float(max(0.0, min(80.0, sl_risk_pct))), 2)

    recent_turnover = (close * volume).tail(20)
    avg_daily_turnover_cr = round(
        float(recent_turnover.mean() / 1e7) if not recent_turnover.empty else 0.0,
        2,
    )
    liquidity_caution = bool(avg_daily_turnover_cr < 10.0)

    # Composite Downside Risk Score (0-100; Higher = Riskier)
    if max_drawdown_pct <= 10.0:
        dd_risk = max_drawdown_pct * 1.5
    else:
        dd_risk = min(100.0, 15.0 + (max_drawdown_pct - 10.0) * (85.0 / 35.0))

    cvar_risk = min(100.0, max(0.0, cvar_95_monthly_pct * (100.0 / 30.0)))

    if downside_beta <= 0.5:
        beta_risk = max(0.0, downside_beta * 20.0)
    elif downside_beta <= 1.5:
        beta_risk = 10.0 + (downside_beta - 0.5) * 55.0
    else:
        beta_risk = min(100.0, 65.0 + (downside_beta - 1.5) * 70.0)

    sl_risk = min(100.0, max(0.0, stop_loss_risk_pct * (100.0 / 20.0)))

    if avg_daily_turnover_cr >= 10.0:
        liq_risk = 0.0
    elif avg_daily_turnover_cr >= 3.0:
        liq_risk = ((10.0 - avg_daily_turnover_cr) / 7.0) * 100.0
    else:
        liq_risk = 100.0

    downside_risk_score = round(
        float(
            np.clip(
                0.30 * dd_risk
                + 0.25 * cvar_risk
                + 0.20 * beta_risk
                + 0.15 * sl_risk
                + 0.10 * liq_risk,
                0.0,
                100.0,
            )
        ),
        2,
    )
    risk_tier = _risk_tier_from_score(downside_risk_score)
    max_position_pct = _risk_budgeted_position_size(
        stop_loss_risk_pct, cap_tier, risk_tier, target_portfolio_risk_pct
    )

    return {
        "max_drawdown_pct": max_drawdown_pct,
        "downside_vol_pct": downside_vol_pct,
        "sortino_ratio": sortino_ratio,
        "var_95_monthly_pct": var_95_monthly_pct,
        "cvar_95_monthly_pct": cvar_95_monthly_pct,
        "downside_beta": downside_beta,
        "stop_loss_risk_pct": stop_loss_risk_pct,
        "avg_daily_turnover_cr": avg_daily_turnover_cr,
        "liquidity_caution": liquidity_caution,
        "downside_risk_score": downside_risk_score,
        "risk_tier": risk_tier,
        "downside_risk_label": _format_downside_risk_label(risk_tier, downside_risk_score),
        "max_position_pct": max_position_pct,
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

    n = len(close)
    previous_close = np.r_[close[0], close[:-1]]
    true_range = np.maximum(
        high - low,
        np.maximum(
            np.abs(high - previous_close),
            np.abs(low - previous_close),
        ),
    )
    atr = float(np.mean(true_range[max(0, n - 14) : n]))
    if not math.isfinite(atr) or atr <= 0:
        atr = float(np.mean(np.abs(np.diff(close)))) if n > 1 else 0.0
    atr = max(float(atr), abs(float(np.median(close))) * 1e-6, 1e-9)

    prominence = max(0.5 * atr, abs(float(np.mean(close))) * 1e-6)
    peaks, _ = scipy.signal.find_peaks(
        close, prominence=prominence, distance=6
    )
    troughs, _ = scipy.signal.find_peaks(
        -close, prominence=prominence, distance=6
    )

    candidates: list[dict[str, Any]] = []
    pivot_indices = list(peaks) + list(troughs)
    pivot_points = [
        {
            "index": int(index),
            "price": float(close[index]),
            "type": "peak" if index in set(peaks) else "trough",
        }
        for index in sorted(pivot_indices)
    ]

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
        first_third = close[: n // 3]
        middle_third = close[n // 3 : 2 * n // 3]
        recent = close[-n // 3 :]
        recent_high = float(np.max(recent))
        recent_low = float(np.min(recent))
        first_low = float(np.min(first_third))
        middle_low = float(np.min(middle_third))
        if (
            recent_high > float(np.max(close[: -n // 3]))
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
        first = close[: n - n // 3]
        recent = close[-n // 3 :]
        baseline = float(np.mean(first))
        recent_move = float(np.mean(recent[-max(5, n // 20) :]) - np.mean(recent[: max(5, n // 20)]))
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
        recent = close[-min(20, n) :]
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


def _optional_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def find_stock_opportunities(
    investment_term: str,
    filters: dict[str, Any] | None = None,
    universe: list[str] | None = None,
    *,
    scan_scope: str = "curated",
    risk_profile: str = "Balanced",
) -> pd.DataFrame:
    """Rank all-cap NSE opportunities with term weights and downside risk discipline."""
    term = str(investment_term or "").strip().casefold().replace("_", "-")
    term = "-".join(term.split())
    term = _TERM_ALIASES.get(term, term)
    if term not in _TERM_WEIGHTS:
        raise ValueError(
            "investment_term must be Intraday, Short-Term, Medium-Term, or Long-Term"
        )

    filters = filters if isinstance(filters, dict) else {}
    effective_scope = str(filters.get("scan_scope", scan_scope) or "curated")
    effective_risk_profile = str(
        filters.get("risk_profile", risk_profile) or "Balanced"
    ).strip().casefold()
    safety_weight = _RISK_PROFILE_SAFETY_WEIGHTS.get(effective_risk_profile, 0.20)

    cap_filter_raw = filters.get("cap_tier")
    cap_filter = (
        None
        if not cap_filter_raw or str(cap_filter_raw).strip().casefold() in ("all", "all caps")
        else str(cap_filter_raw).strip()
    )

    cap_bucket_map: dict[str, str] = {}
    industry_map: dict[str, str] = {}
    if universe is not None:
        symbols = list(
            dict.fromkeys(
                filter(None, map(format_stock_ticker, universe))
            )
        )
        for sym in symbols:
            meta = CURATED_ALL_CAP_UNIVERSE.get(sym, {})
            cap_bucket_map[sym] = meta.get("cap_bucket", "Large Cap")
            industry_map[sym] = meta.get("industry", "Unknown")
    else:
        universe_df = get_all_cap_universe(mode=effective_scope)
        if cap_filter is not None and any(
            token in effective_scope.casefold() for token in ("extended", "500", "deep")
        ):
            universe_df = universe_df.loc[
                universe_df["cap_bucket"].str.casefold() == cap_filter.casefold()
            ]
        symbols = []
        for _, urow in universe_df.iterrows():
            sym = format_stock_ticker(str(urow.get("ticker") or ""))
            if not sym or sym in cap_bucket_map:
                continue
            symbols.append(sym)
            cap_bucket_map[sym] = str(urow.get("cap_bucket") or "Large Cap")
            industry_map[sym] = str(urow.get("industry") or "Unknown")

    if not symbols:
        return pd.DataFrame(columns=_OPPORTUNITY_COLUMNS)

    # Stage 1: Batch OHLCV + benchmark download, pattern detection, and downside risk
    benchmark_df = _empty_ohlcv()
    if load_batch_ohlcv is not _DEFAULT_LOAD_BATCH_OHLCV:
        try:
            daily_data = load_batch_ohlcv(symbols)
        except Exception:
            daily_data = {}
    else:
        try:
            daily_data, benchmark_df = load_stage1_ohlcv(symbols)
        except Exception:
            daily_data, benchmark_df = {}, _empty_ohlcv()

    if not isinstance(daily_data, dict):
        daily_data = {}
    if not isinstance(benchmark_df, pd.DataFrame):
        benchmark_df = _empty_ohlcv()

    weights = _TERM_WEIGHTS[term]
    is_extended = any(
        token in effective_scope.casefold() for token in ("extended", "500", "deep")
    )

    stage1_candidates: list[dict[str, Any]] = []
    for symbol in symbols:
        daily = daily_data.get(symbol, _empty_ohlcv())
        if not isinstance(daily, pd.DataFrame):
            daily = _empty_ohlcv()
        try:
            pattern = detect_chart_patterns(daily)
        except Exception:
            pattern = _neutral_chart_result("Insufficient Data", "Structural fallback")
        if not isinstance(pattern, dict):
            pattern = _neutral_chart_result("Insufficient Data", "Structural fallback")

        initial_cap = cap_bucket_map.get(symbol, "Large Cap")
        pattern_category = str(pattern.get("pattern_category") or "Other")
        pattern_stop = _optional_float(pattern.get("stop_loss"))
        pattern_entry = _optional_float(pattern.get("entry"))
        if pattern_category == "Structural fallback":
            pattern_stop = None

        risk_metrics = compute_downside_risk(
            daily,
            benchmark_df,
            entry_price=pattern_entry,
            stop_loss=pattern_stop,
            cap_tier=initial_cap,
        )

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
        rr_score = float(np.clip(risk_reward, 0.0, 5.0) * 20.0)
        prelim_score = (
            confidence * weights["technical"]
            + rr_score * weights["risk_reward"]
            + (100.0 - risk_metrics["downside_risk_score"]) * safety_weight
        )
        stage1_candidates.append(
            {
                "symbol": symbol,
                "initial_cap": initial_cap,
                "daily": daily,
                "pattern": pattern,
                "risk": risk_metrics,
                "prelim_score": prelim_score,
            }
        )

    # Shortlist top 20 per cap tier (max 60 total) in Extended Nifty 500 mode
    if is_extended and len(stage1_candidates) > 60:
        shortlisted: list[dict[str, Any]] = []
        for tier in ("Large Cap", "Mid Cap", "Small Cap"):
            tier_items = [c for c in stage1_candidates if c["initial_cap"] == tier]
            tier_items.sort(key=lambda item: (-item["prelim_score"], item["symbol"]))
            shortlisted.extend(tier_items[:20])
        stage1_candidates = shortlisted
    elif is_extended:
        # Enforce <= 20 per tier whenever a tier exceeds 20 in extended mode
        shortlisted = []
        for tier in ("Large Cap", "Mid Cap", "Small Cap"):
            tier_items = [c for c in stage1_candidates if c["initial_cap"] == tier]
            tier_items.sort(key=lambda item: (-item["prelim_score"], item["symbol"]))
            shortlisted.extend(tier_items[:20])
        stage1_candidates = shortlisted

    shortlisted_symbols = [item["symbol"] for item in stage1_candidates]
    if not shortlisted_symbols:
        return pd.DataFrame(columns=_OPPORTUNITY_COLUMNS)

    # Stage 2: Targeted fundamental enrichment (and intraday 5m bars if needed)
    try:
        fundamentals_data = fetch_fundamentals_batch(shortlisted_symbols)
    except Exception:
        fundamentals_data = {}
    if not isinstance(fundamentals_data, dict):
        fundamentals_data = {}

    intraday_data: dict[str, pd.DataFrame] = {}
    if term == "intraday":
        try:
            intraday_data = load_batch_intraday_ohlcv(shortlisted_symbols)
        except Exception:
            intraday_data = {}
    if not isinstance(intraday_data, dict):
        intraday_data = {}

    sector_filter = filters.get("sector")
    pattern_filter = filters.get("pattern", filters.get("required_pattern"))
    minimum_score = _opportunity_score_value(
        filters.get("min_match_score", filters.get("min_score", 0.0)),
        default=0.0,
    )
    min_roe = _optional_float(filters.get("min_roe"))
    max_pe = _optional_float(filters.get("max_pe"))
    max_de = _optional_float(filters.get("max_de"))
    max_downside_risk = _optional_float(filters.get("max_downside_risk"))
    max_drawdown = _optional_float(filters.get("max_drawdown"))
    min_liquidity_cr = _optional_float(filters.get("min_liquidity_cr"))

    if isinstance(sector_filter, str):
        sector_filter = [sector_filter]
    accepted_sectors = (
        {str(value).strip().casefold() for value in sector_filter if str(value).strip()}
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
    for item in stage1_candidates:
        symbol = item["symbol"]
        daily = item["daily"]
        pattern = item["pattern"]
        risk = dict(item["risk"])

        info = fundamentals_data.get(symbol, {})
        info = info if isinstance(info, dict) else {}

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

        cap_tier, market_cap_cr = classify_amfi_cap_tier(
            info.get("marketCap"),
            fallback_tier=item["initial_cap"],
        )
        risk["max_position_pct"] = _risk_budgeted_position_size(
            risk["stop_loss_risk_pct"],
            cap_tier,
            risk["risk_tier"],
        )

        fundamental = score_fundamentals(info)
        fundamental_score = float(fundamental["fundamental_score"])
        debt_exempt = bool(fundamental.get("debt_exempt"))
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
        base_match_score = round(
            fundamental_score * weights["fundamental"]
            + technical_score * weights["technical"]
            + risk_reward_score * weights["risk_reward"],
            2,
        )
        downside_safety_score = 100.0 - float(risk["downside_risk_score"])
        opportunity_score = round(
            float(
                np.clip(
                    (1.0 - safety_weight) * base_match_score
                    + safety_weight * downside_safety_score,
                    0.0,
                    100.0,
                )
            ),
            2,
        )

        sector = str(info.get("sector") or industry_map.get(symbol) or "Unknown")
        detected_pattern = str(pattern.get("pattern_name") or "Insufficient Data")
        pattern_category = str(pattern.get("pattern_category") or "Other")

        roe = _finite_number(info, "returnOnEquity")
        roe_pct = round(roe * 100.0, 2) if roe is not None else np.nan
        pe = _finite_number(info, "trailingPE")
        de = _finite_number(info, "debtToEquity")

        if cap_filter is not None and cap_tier.casefold() != cap_filter.casefold():
            continue
        if accepted_sectors and sector.strip().casefold() not in accepted_sectors:
            continue
        if accepted_patterns and not any(
            requested == pattern_category.casefold()
            or requested in detected_pattern.casefold()
            for requested in accepted_patterns
        ):
            continue
        if opportunity_score < minimum_score:
            continue
        if min_roe is not None and min_roe > 0 and (not math.isfinite(roe_pct) or roe_pct < min_roe):
            continue
        if max_pe is not None and pe is not None and pe > max_pe:
            continue
        if max_de is not None and not debt_exempt and de is not None and de > max_de:
            continue
        if max_downside_risk is not None and risk["downside_risk_score"] > max_downside_risk:
            continue
        if max_drawdown is not None and risk["max_drawdown_pct"] > max_drawdown:
            continue
        if min_liquidity_cr is not None and risk["avg_daily_turnover_cr"] < min_liquidity_cr:
            continue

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
            if opportunity_score >= 80
            else "Buy"
            if opportunity_score >= 65
            else "Watch"
            if opportunity_score >= 50
            else "Avoid"
        )
        rows.append(
            {
                "Ticker": symbol,
                "Cap Tier": cap_tier,
                "Mkt Cap (₹ Cr)": market_cap_cr,
                "Sector": sector,
                "CMP (₹)": round(current_price, 2),
                "Match Score": opportunity_score,
                "Fundamental Score": fundamental_score,
                "Detected Pattern": detected_pattern,
                "Pattern Category": pattern_category,
                "Pattern Confidence (%)": round(confidence, 2),
                "ROE (%)": roe_pct,
                "P/E": round(pe, 2) if pe is not None else np.nan,
                "Debt/Equity": round(de, 2) if de is not None else np.nan,
                "Rev Growth (%)": (
                    round(growth * 100.0, 2) if growth is not None else np.nan
                ),
                "Entry (₹)": entry,
                "Stop Loss (₹)": stop_loss,
                "Target (₹)": target,
                "Entry / Target (₹)": f"₹{entry:,.2f} / ₹{target:,.2f}",
                "R:R": round(risk_reward, 2),
                "Downside Risk Score": risk["downside_risk_score"],
                "Downside Risk Tier": risk["risk_tier"],
                "Downside Risk": risk["downside_risk_label"],
                "1Y Max DD (%)": risk["max_drawdown_pct"],
                "95% Mo. VaR (%)": risk["var_95_monthly_pct"],
                "95% Mo. CVaR (%)": risk["cvar_95_monthly_pct"],
                "Downside Dev (%)": risk["downside_vol_pct"],
                "Sortino": risk["sortino_ratio"],
                "Downside Beta": risk["downside_beta"],
                "SL Risk (%)": risk["stop_loss_risk_pct"],
                "Daily Liq (₹ Cr)": risk["avg_daily_turnover_cr"],
                "Liquidity Caution": risk["liquidity_caution"],
                "Max Alloc (%)": risk["max_position_pct"],
                "opportunity_score": opportunity_score,
                "base_match_score": base_match_score,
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
