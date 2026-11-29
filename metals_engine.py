"""Metals & Commodities quantitative engine powered by yfinance.

Provides live global commodity prices converted to Indian Rupee units,
multi-metal investment scoring, Gold-to-Silver Ratio valuation,
cross-asset correlation analysis, and equity + metals portfolio simulation.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

# ── Constants ────────────────────────────────────────────────────────────────

TROY_OZ_TO_GRAMS = 31.1035
LB_TO_KG = 2.20462
TRADING_DAYS = 252

METAL_UNIVERSE: dict[str, dict[str, Any]] = {
    "Gold": {
        "ticker": "GC=F",
        "unit": "/10g",
        "unit_label": "INR / 10 grams",
        "role": "Safe Haven",
        "inr_multiplier": 10.0 / TROY_OZ_TO_GRAMS,
        "base_usd": 1950.0,
        "synth_cagr": 0.09,
        "synth_vol": 0.14,
        # Indian gold ETF used as the primary INR price source.
        # GOLDBEES.NS (Nippon India Gold ETF) tracks domestic Indian gold
        # prices inclusive of import duties, GST, and local premiums — giving
        # true Indian market gold prices rather than COMEX × FX conversion.
        "india_etf_ticker": "GOLDBEES.NS",
        # Each GOLDBEES unit ≈ 0.01 grams of gold, so multiply NAV by this
        # calibration factor to get approximate INR / 10 grams.
        "india_etf_per10g_factor": None,  # auto-calibrated at runtime
    },
    "Silver": {
        "ticker": "SI=F",
        "unit": "/1kg",
        "unit_label": "INR / 1 kg",
        "role": "Hybrid Monetary-Industrial",
        "inr_multiplier": 1000.0 / TROY_OZ_TO_GRAMS,
        "base_usd": 24.5,
        "synth_cagr": 0.07,
        "synth_vol": 0.22,
        "india_etf_ticker": "SILVERBEES.NS",
        "india_etf_per10g_factor": None,
    },
    "Platinum": {
        "ticker": "PL=F",
        "unit": "/10g",
        "unit_label": "INR / 10 grams",
        "role": "Industrial Macro",
        "inr_multiplier": 10.0 / TROY_OZ_TO_GRAMS,
        "base_usd": 920.0,
        "synth_cagr": 0.03,
        "synth_vol": 0.20,
    },
    "Palladium": {
        "ticker": "PA=F",
        "unit": "/10g",
        "unit_label": "INR / 10 grams",
        "role": "Industrial Macro",
        "inr_multiplier": 10.0 / TROY_OZ_TO_GRAMS,
        "base_usd": 1050.0,
        "synth_cagr": -0.05,
        "synth_vol": 0.30,
    },
    "Copper": {
        "ticker": "HG=F",
        "unit": "/1kg",
        "unit_label": "INR / 1 kg",
        "role": "Industrial Macro",
        "inr_multiplier": LB_TO_KG,
        "base_usd": 3.80,
        "synth_cagr": 0.05,
        "synth_vol": 0.18,
    },
}

ETF_TICKERS = ("GOLDBEES.NS", "SILVERBEES.NS", "HDFCGOLD.NS")
FX_TICKER = "USDINR=X"
NIFTY_TICKER = "^NSEI"


# ── Synthetic Fallback ──────────────────────────────────────────────────────

def _synth_series(
    name: str, base: float, cagr: float, vol: float, days: int,
) -> pd.Series:
    """Deterministic synthetic daily price series for offline / sandbox mode."""
    seed = int(hashlib.md5(name.encode()).hexdigest()[:8], 16) % 10_000
    rng = np.random.RandomState(seed)
    mu = cagr / TRADING_DAYS
    sigma = vol / np.sqrt(TRADING_DAYS)
    returns = rng.normal(loc=mu, scale=sigma, size=days)
    dates = pd.date_range(end=pd.Timestamp.now().normalize(), periods=days, freq="B")
    return pd.Series(base * np.exp(np.cumsum(returns)), index=dates, name=name)


def _build_synthetic_bundle() -> dict[str, Any]:
    """Complete synthetic metals bundle for offline / sandbox environments."""
    days = 1300
    dates = pd.date_range(end=pd.Timestamp.now().normalize(), periods=days, freq="B")

    usdinr = _synth_series("USDINR", 75.0, 0.032, 0.055, days).reindex(dates).ffill().bfill()

    # Generate co-integrated monetary metals so GSR stays realistically bounded around 70-85
    gold_usd = _synth_series("Gold_usd", 1950.0, 0.095, 0.135, days).reindex(dates).ffill().bfill()
    
    # Silver shares 80% monetary return factor with Gold plus 20% industrial volatility
    silver_seed = int(hashlib.md5(b"Silver_idiosyncratic").hexdigest()[:8], 16) % 10_000
    silver_rng = np.random.RandomState(silver_seed)
    gold_ret = gold_usd.pct_change().fillna(0.0)
    silver_idio = silver_rng.normal(0.0, 0.12 / np.sqrt(TRADING_DAYS), days)
    silver_combined_ret = 0.82 * gold_ret.to_numpy() + 0.18 * silver_idio - 0.00005
    silver_curve = 25.0 * np.exp(np.cumsum(silver_combined_ret))
    silver_usd = pd.Series(silver_curve, index=dates, name="Silver_usd")

    prices = pd.DataFrame(index=dates)
    prices["gold_usd"] = gold_usd
    prices["gold_inr"] = gold_usd * METAL_UNIVERSE["Gold"]["inr_multiplier"] * usdinr
    prices["silver_usd"] = silver_usd
    prices["silver_inr"] = silver_usd * METAL_UNIVERSE["Silver"]["inr_multiplier"] * usdinr

    for name in ["Platinum", "Palladium", "Copper"]:
        meta = METAL_UNIVERSE[name]
        usd = _synth_series(
            f"{name}_usd", meta["base_usd"], meta["synth_cagr"], meta["synth_vol"], days,
        ).reindex(dates).ffill().bfill()
        prices[f"{name.lower()}_usd"] = usd
        prices[f"{name.lower()}_inr"] = usd * meta["inr_multiplier"] * usdinr

    nifty = _synth_series("Nifty50", 15_000.0, 0.13, 0.155, days).reindex(dates).ffill().bfill()

    etf = pd.DataFrame(index=dates)
    for ticker, base, cagr, vol in [
        ("GOLDBEES.NS", 46.0, 0.11, 0.12),
        ("SILVERBEES.NS", 68.0, 0.09, 0.18),
        ("HDFCGOLD.NS", 51.0, 0.11, 0.12),
    ]:
        etf[ticker] = _synth_series(ticker, base, cagr, vol, days).reindex(dates).ffill().bfill()

    return {
        "prices": prices,
        "usdinr": usdinr,
        "latest_usdinr": float(usdinr.iloc[-1]),
        "etf_prices": etf,
        "nifty": nifty,
        "is_fallback": True,
    }


# ── Data Fetching ───────────────────────────────────────────────────────────

def _download_one(ticker: str, period: str = "6y") -> pd.Series:
    """Download a single ticker's daily close via yfinance."""
    import yfinance as yf

    try:
        data = yf.download(
            ticker, period=period, progress=False, auto_adjust=True, threads=False,
        )
        if data is None or data.empty:
            return pd.Series(dtype=float, name=ticker)
        close = data["Close"]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        close.index = pd.to_datetime(close.index).tz_localize(None)
        return close.dropna().rename(ticker)
    except Exception:
        return pd.Series(dtype=float, name=ticker)


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_metals_bundle(lookback_years: int = 5) -> dict[str, Any]:
    """Fetch and align 5-year daily metals, FX, Nifty, and NSE ETF prices.

    **Indian-first pricing**: For Gold and Silver, the primary INR price source
    is the NSE-listed Indian Gold/Silver ETFs (GOLDBEES.NS, SILVERBEES.NS).
    These track domestic Indian prices inclusive of import duties, GST, and
    local premiums — giving true Indian market prices rather than a simple
    COMEX × FX conversion.  The ETF NAV is calibrated against the COMEX-derived
    price to produce an accurate INR-per-unit series.  COMEX × FX is used only
    as a fallback when Indian ETF data is unavailable.

    For Platinum, Palladium, and Copper (no liquid Indian ETFs), COMEX × FX
    conversion is retained.

    Uses ThreadPoolExecutor for parallel downloads.
    Falls back to deterministic synthetic data if yfinance is unreachable.
    """
    # Collect all unique tickers to download
    india_etf_tickers = {
        m["india_etf_ticker"]
        for m in METAL_UNIVERSE.values()
        if m.get("india_etf_ticker")
    }
    all_tickers = list(
        set(
            [m["ticker"] for m in METAL_UNIVERSE.values()]
            + [FX_TICKER, NIFTY_TICKER]
            + list(ETF_TICKERS)
        )
        | india_etf_tickers
    )
    period = f"{lookback_years + 1}y"

    raw: dict[str, pd.Series] = {}
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=min(10, len(all_tickers)),
    ) as pool:
        future_map = {
            pool.submit(_download_one, t, period): t for t in all_tickers
        }
        for future in concurrent.futures.as_completed(future_map):
            ticker = future_map[future]
            try:
                raw[ticker] = future.result()
            except Exception:
                raw[ticker] = pd.Series(dtype=float, name=ticker)

    # Validate critical series are available
    metals_ok = all(
        not raw.get(m["ticker"], pd.Series(dtype=float)).empty
        for m in METAL_UNIVERSE.values()
    )
    fx_ok = not raw.get(FX_TICKER, pd.Series(dtype=float)).empty
    if not metals_ok or not fx_ok:
        return _build_synthetic_bundle()

    # Build aligned price frame
    usdinr_raw = raw[FX_TICKER].sort_index()
    nifty_raw = raw.get(NIFTY_TICKER, pd.Series(dtype=float))

    all_indices = [s.index for s in raw.values() if not s.empty]
    if not all_indices:
        return _build_synthetic_bundle()

    common_start = max(idx.min() for idx in all_indices)
    common_end = min(idx.max() for idx in all_indices)
    cutoff = common_end - pd.DateOffset(years=lookback_years)
    start = max(common_start, cutoff)
    dates = pd.date_range(start, common_end, freq="B")

    usdinr = usdinr_raw.reindex(dates).ffill().bfill()
    if usdinr.empty or usdinr.isna().all():
        return _build_synthetic_bundle()

    prices = pd.DataFrame(index=dates)
    for name, meta in METAL_UNIVERSE.items():
        usd = raw.get(meta["ticker"], pd.Series(dtype=float)).reindex(dates).ffill().bfill()
        prices[f"{name.lower()}_usd"] = usd

        # ── Indian-first INR pricing ──
        # For metals with an Indian ETF proxy, use the ETF's daily returns
        # to build an INR price series anchored to the COMEX-derived level.
        # This captures Indian import duties, GST, and local premiums that
        # a simple COMEX × FX conversion misses.
        india_etf_ticker = meta.get("india_etf_ticker")
        india_etf_raw = raw.get(india_etf_ticker, pd.Series(dtype=float)) if india_etf_ticker else pd.Series(dtype=float)

        if not india_etf_raw.empty and len(india_etf_raw.dropna()) > 30:
            # Use Indian ETF as primary INR source
            etf_aligned = india_etf_raw.reindex(dates).ffill().bfill()
            # Calibration: compute the ratio between the COMEX-derived INR
            # price and the ETF NAV at the latest overlap point so the
            # absolute level matches INR-per-unit expectations (e.g. /10g).
            comex_inr = usd * meta["inr_multiplier"] * usdinr
            # Find the last date where both ETF and COMEX-derived prices are valid
            overlap = pd.DataFrame({"etf": etf_aligned, "comex_inr": comex_inr}).dropna()
            if len(overlap) > 5:
                # Use the median ratio over the last 20 trading days for stability
                tail_window = overlap.tail(20)
                cal_factor = float((tail_window["comex_inr"] / tail_window["etf"]).median())
                # Build INR series from ETF returns anchored to calibrated level
                inr_from_etf = etf_aligned * cal_factor
                prices[f"{name.lower()}_inr"] = inr_from_etf
            else:
                # Not enough overlap — fall back to COMEX × FX
                prices[f"{name.lower()}_inr"] = comex_inr
        else:
            # No Indian ETF available — use COMEX × FX conversion
            prices[f"{name.lower()}_inr"] = usd * meta["inr_multiplier"] * usdinr

    if not nifty_raw.empty:
        nifty = nifty_raw.reindex(dates).ffill().bfill()
    else:
        nifty = _synth_series("Nifty50", 15_000.0, 0.12, 0.16, len(dates))
        nifty = nifty.reindex(dates).ffill().bfill()

    etf = pd.DataFrame(index=dates)
    for ticker in ETF_TICKERS:
        s = raw.get(ticker, pd.Series(dtype=float))
        if s.empty:
            etf[ticker] = _synth_series(ticker, 50.0, 0.09, 0.14, len(dates)).reindex(dates).ffill().bfill()
        else:
            etf[ticker] = s.reindex(dates).ffill().bfill()

    return {
        "prices": prices.dropna(how="all"),
        "usdinr": usdinr,
        "latest_usdinr": float(usdinr.iloc[-1]),
        "etf_prices": etf.dropna(how="all"),
        "nifty": nifty,
        "is_fallback": False,
    }


# ── Technical Indicators ────────────────────────────────────────────────────

def _rsi(series: pd.Series, period: int = 14) -> float:
    """Compute the latest RSI value from a price series."""
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if len(clean) < period + 1:
        return 50.0
    delta = clean.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi_val = 100 - (100 / (1 + rs))
    last = rsi_val.iloc[-1] if not rsi_val.empty else 50.0
    return float(last) if np.isfinite(last) else 50.0


def _sma(series: pd.Series, window: int) -> float:
    """Compute the latest SMA value from a price series."""
    vals = pd.to_numeric(series, errors="coerce").dropna()
    if vals.empty:
        return np.nan
    result = vals.rolling(window, min_periods=1).mean().iloc[-1]
    return float(result) if np.isfinite(result) else np.nan


# ── Metal Analysis Engine ───────────────────────────────────────────────────

def analyze_metals(
    bundle: dict[str, Any],
    lookback: str = "3Y",
    rf_rate: float = 0.068,
) -> pd.DataFrame:
    """Compute multi-metric performance, technical state, and investment score for each metal.

    Returns a DataFrame with one row per metal containing price, return, risk,
    technical, and scoring columns.
    """
    prices = bundle["prices"]
    nifty = bundle["nifty"]

    lookback_map = {"1Y": TRADING_DAYS, "3Y": 3 * TRADING_DAYS, "5Y": 5 * TRADING_DAYS}
    n_days = lookback_map.get(lookback, 3 * TRADING_DAYS)

    rows: list[dict[str, Any]] = []
    for name, meta in METAL_UNIVERSE.items():
        col_usd = f"{name.lower()}_usd"
        col_inr = f"{name.lower()}_inr"
        if col_usd not in prices or col_inr not in prices:
            continue

        usd_full = prices[col_usd].dropna()
        inr_full = prices[col_inr].dropna()
        if len(usd_full) < 10 or len(inr_full) < 10:
            continue

        usd = usd_full.tail(n_days)
        inr = inr_full.tail(n_days)
        nifty_window = nifty.reindex(inr.index).ffill().bfill().dropna()

        # ── Prices ──
        price_usd = float(usd.iloc[-1])
        price_inr = float(inr.iloc[-1])
        day_change = (
            float((usd.iloc[-1] / usd.iloc[-2] - 1) * 100) if len(usd) >= 2 else 0.0
        )

        # ── CAGR ──
        years = len(inr) / TRADING_DAYS
        if years > 0 and inr.iloc[0] > 0 and usd.iloc[0] > 0:
            cagr_inr = float(((inr.iloc[-1] / inr.iloc[0]) ** (1 / years) - 1) * 100)
            cagr_usd = float(((usd.iloc[-1] / usd.iloc[0]) ** (1 / years) - 1) * 100)
        else:
            cagr_inr = cagr_usd = 0.0
        fx_tailwind = cagr_inr - cagr_usd

        # ── Risk ──
        daily_ret = inr.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
        vol = float(daily_ret.std() * np.sqrt(TRADING_DAYS) * 100) if len(daily_ret) > 1 else 0.0
        sharpe = ((cagr_inr / 100) - rf_rate) / (vol / 100) if vol > 0 else 0.0

        # ── Max drawdown ──
        cummax = inr.cummax()
        drawdown = ((inr - cummax) / cummax.replace(0, np.nan)) * 100
        max_dd = float(drawdown.min()) if not drawdown.empty else 0.0

        # ── Technicals ──
        rsi_val = _rsi(inr, 14)
        sma50 = _sma(inr, 50)
        sma200 = _sma(inr, 200)

        if np.isfinite(sma50) and np.isfinite(sma200):
            if price_inr > sma50 and sma50 > sma200:
                trend = "Uptrend"
            elif price_inr < sma50 and sma50 < sma200:
                trend = "Downtrend"
            else:
                trend = "Correction"
        else:
            trend = "Correction"

        # ── Nifty correlation ──
        corr = 0.0
        if len(nifty_window) > 30:
            metal_ret = inr.reindex(nifty_window.index).pct_change().dropna()
            nifty_ret = nifty_window.pct_change().dropna()
            common = pd.concat([metal_ret.rename("m"), nifty_ret.rename("n")], axis=1).dropna()
            if len(common) > 10:
                c = common["m"].corr(common["n"])
                corr = float(c) if np.isfinite(c) else 0.0

        # ── Investment Score (0–100) ──
        # 1. Trend alignment (35 %)
        trend_score = {"Uptrend": 95.0, "Correction": 50.0, "Downtrend": 15.0}[trend]

        # 2. Risk-adjusted momentum / Sharpe (30 %)
        sharpe_score = float(np.clip(50 + sharpe * 25, 0, 100))

        # 3. RSI valuation discipline (20 %)
        if 40 <= rsi_val <= 65:
            rsi_score = 95.0
        elif 30 <= rsi_val <= 78:
            rsi_score = 60.0
        else:
            rsi_score = 20.0

        # 4. Diversification benefit (15 %) — lower Nifty correlation → higher
        div_score = float(np.clip(80 - corr * 60, 0, 100))

        rating_score = float(np.clip(
            0.35 * trend_score
            + 0.30 * sharpe_score
            + 0.20 * rsi_score
            + 0.15 * div_score,
            0, 100,
        ))

        if rating_score >= 75:
            action = "Strong Accumulate"
        elif rating_score >= 60:
            action = "Accumulate"
        elif rating_score >= 45:
            action = "Hold"
        else:
            action = "Trim / Caution"

        rows.append({
            "Metal": name,
            "Role": meta["role"],
            "Unit": meta["unit"],
            "price_inr": price_inr,
            "price_usd": price_usd,
            "day_change_pct": day_change,
            "cagr_inr": cagr_inr,
            "cagr_usd": cagr_usd,
            "fx_tailwind": fx_tailwind,
            "volatility": vol,
            "sharpe": sharpe,
            "max_drawdown": max_dd,
            "rsi_14": rsi_val,
            "sma_50": sma50,
            "sma_200": sma200,
            "trend_regime": trend,
            "nifty_corr": corr,
            "rating_score": rating_score,
            "action_signal": action,
        })

    return pd.DataFrame(rows)


# ── Gold-Silver Ratio ───────────────────────────────────────────────────────

def compute_gold_silver_ratio(bundle: dict[str, Any]) -> dict[str, Any]:
    """Compute the Gold-to-Silver Ratio (GSR) with 5-year statistics and valuation zone."""
    prices = bundle["prices"]
    gold_usd = prices.get("gold_usd", pd.Series(dtype=float)).dropna()
    silver_usd = prices.get("silver_usd", pd.Series(dtype=float)).dropna()

    _empty = {
        "current_gsr": np.nan,
        "mean_5y_gsr": np.nan,
        "std_5y_gsr": np.nan,
        "percentile_rank": np.nan,
        "valuation_zone": "Data Unavailable",
        "gsr_series": pd.Series(dtype=float),
    }
    if gold_usd.empty or silver_usd.empty:
        return _empty

    combined = pd.concat(
        [gold_usd.rename("gold"), silver_usd.rename("silver")], axis=1,
    ).dropna()
    if combined.empty or (combined["silver"] <= 0).all():
        return _empty

    gsr = (combined["gold"] / combined["silver"].replace(0, np.nan)).dropna()
    if gsr.empty:
        return _empty

    current = float(gsr.iloc[-1])
    mean_gsr = float(gsr.mean())
    std_gsr = float(gsr.std())
    percentile = float((gsr < current).mean() * 100)

    if current > 85:
        zone = "Silver Deep Value vs. Gold (Favor Silver Tilt)"
    elif current > 75:
        zone = "Silver Attractively Priced"
    elif current >= 65:
        zone = "Balanced Fair-Value Zone"
    else:
        zone = "Gold Favored vs. Silver (Favor Gold Tilt)"

    return {
        "current_gsr": current,
        "mean_5y_gsr": mean_gsr,
        "std_5y_gsr": std_gsr,
        "percentile_rank": percentile,
        "valuation_zone": zone,
        "gsr_series": gsr,
    }


# ── Diversification & Crash Hedge ───────────────────────────────────────────

def compute_diversification_metrics(
    bundle: dict[str, Any],
    mf_nav_series: pd.Series | None = None,
) -> dict[str, Any]:
    """Compute cross-asset correlation matrix and equity crash month hedge analysis.

    Isolates months where Nifty 50 returned < -2 % and calculates the average
    monthly return of each metal during those crash months, proving which assets
    act as genuine safe-haven shields.
    """
    prices = bundle["prices"]
    nifty = bundle["nifty"]

    series_map: dict[str, pd.Series] = {"Nifty 50": nifty}
    if mf_nav_series is not None and not mf_nav_series.empty:
        series_map["Top MF"] = mf_nav_series

    for name in METAL_UNIVERSE:
        col = f"{name.lower()}_inr"
        if col in prices:
            series_map[f"{name} (INR)"] = prices[col]

    aligned = pd.DataFrame(series_map).dropna()
    _empty: dict[str, Any] = {
        "correlation_matrix": pd.DataFrame(),
        "crash_months": pd.DataFrame(),
        "crash_alpha": {},
    }
    if len(aligned) < 30:
        return _empty

    daily_returns = aligned.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    corr_matrix = daily_returns.corr()

    # Monthly returns for crash analysis
    monthly = aligned.resample("ME").last().pct_change().dropna() * 100
    if monthly.empty or "Nifty 50" not in monthly:
        return {"correlation_matrix": corr_matrix, "crash_months": pd.DataFrame(), "crash_alpha": {}}

    crash_mask = monthly["Nifty 50"] < -2.0
    crash_months = monthly.loc[crash_mask]
    crash_alpha: dict[str, float] = {}
    for col in monthly.columns:
        crash_alpha[col] = float(crash_months[col].mean()) if crash_mask.any() else 0.0

    return {
        "correlation_matrix": corr_matrix,
        "crash_months": crash_months,
        "crash_alpha": crash_alpha,
    }


# ── Portfolio Blend Optimizer ───────────────────────────────────────────────

def simulate_metal_allocation(
    bundle: dict[str, Any],
    equity_weight: float = 80.0,
    gold_weight: float = 15.0,
    silver_weight: float = 5.0,
    industrial_weight: float = 0.0,
    rebalance: bool = True,
    mf_nav_series: pd.Series | None = None,
    rf_rate: float = 0.068,
) -> dict[str, Any]:
    """Simulate a historical equity + metals diversified portfolio vs. 100 % equity baseline.

    Runs a daily backtest comparing a Baseline (100 % Equity) portfolio against a
    Diversified Blend with the specified weights.  When ``rebalance`` is True,
    portfolio weights are reset to the target allocation on each annual anniversary.

    Returns CAGR, volatility, Sharpe, Sortino, max drawdown, plus downsampled
    cumulative growth and underwater drawdown trajectories for both portfolios.
    """
    prices = bundle["prices"]
    nifty = bundle["nifty"]

    # Normalize weights
    total_w = equity_weight + gold_weight + silver_weight + industrial_weight
    if total_w <= 0:
        total_w, equity_weight = 100.0, 100.0
    eq_w = equity_weight / total_w
    g_w = gold_weight / total_w
    s_w = silver_weight / total_w
    i_w = industrial_weight / total_w

    equity = mf_nav_series if mf_nav_series is not None and not mf_nav_series.empty else nifty
    gold = prices.get("gold_inr", pd.Series(dtype=float))
    silver = prices.get("silver_inr", pd.Series(dtype=float))
    copper = prices.get("copper_inr", pd.Series(dtype=float))

    df = pd.DataFrame({
        "equity": equity,
        "gold": gold,
        "silver": silver,
        "industrial": copper,
    }).dropna()

    _empty_result: dict[str, Any] = {
        "baseline": {"cagr": 0.0, "vol": 0.0, "sharpe": 0.0, "sortino": 0.0, "max_dd": 0.0},
        "blend": {"cagr": 0.0, "vol": 0.0, "sharpe": 0.0, "sortino": 0.0, "max_dd": 0.0},
        "delta": {"cagr": 0.0, "vol": 0.0, "sharpe": 0.0, "max_dd": 0.0},
        "growth_baseline": pd.DataFrame(columns=["date", "value"]),
        "growth_blend": pd.DataFrame(columns=["date", "value"]),
        "drawdown_baseline": pd.DataFrame(columns=["date", "drawdown"]),
        "drawdown_blend": pd.DataFrame(columns=["date", "drawdown"]),
    }
    if len(df) < 30:
        return _empty_result

    returns = df.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    if returns.empty:
        return _empty_result

    weights = np.array([eq_w, g_w, s_w, i_w])

    # Simulate portfolio
    n = len(returns)
    baseline_vals = np.ones(n + 1) * 100.0
    blend_vals = np.ones(n + 1) * 100.0
    asset_vals = weights * 100.0

    # Build rebalance date set
    rebalance_set: set = set()
    if rebalance:
        start_dt = returns.index[0]
        for yr in range(1, 11):
            target = start_dt + pd.DateOffset(years=yr)
            after = returns.index[returns.index >= target]
            if len(after) > 0:
                rebalance_set.add(after[0])

    for i, (dt, row) in enumerate(returns.iterrows()):
        r = row.to_numpy()
        # Baseline (100 % equity)
        baseline_vals[i + 1] = baseline_vals[i] * (1 + r[0])
        # Blend
        asset_vals = asset_vals * (1 + r)
        total = float(asset_vals.sum())
        blend_vals[i + 1] = total
        # Annual rebalance
        if dt in rebalance_set:
            asset_vals = weights * total

    dates = np.concatenate([[df.index[0]], returns.index.to_numpy()])

    def _stats(values: np.ndarray, rf: float) -> dict[str, float]:
        daily_r = np.diff(values) / np.maximum(values[:-1], 1e-12)
        yrs = len(daily_r) / TRADING_DAYS
        if yrs <= 0 or values[0] <= 0:
            return {"cagr": 0.0, "vol": 0.0, "sharpe": 0.0, "sortino": 0.0, "max_dd": 0.0}
        cagr = float(((values[-1] / values[0]) ** (1 / yrs) - 1) * 100)
        vol = float(np.std(daily_r, ddof=1) * np.sqrt(TRADING_DAYS) * 100)
        sharpe = ((cagr / 100) - rf) / (vol / 100) if vol > 0 else 0.0
        downside = np.minimum(0, daily_r - rf / TRADING_DAYS)
        down_dev = float(np.sqrt(np.mean(downside ** 2)) * np.sqrt(TRADING_DAYS))
        sortino = ((cagr / 100) - rf) / down_dev if down_dev > 0 else 0.0
        cm = np.maximum.accumulate(values)
        dd = (values - cm) / np.maximum(cm, 1e-12) * 100
        max_dd = float(np.min(dd))
        return {"cagr": cagr, "vol": vol, "sharpe": sharpe, "sortino": sortino, "max_dd": max_dd}

    b_stats = _stats(baseline_vals, rf_rate)
    d_stats = _stats(blend_vals, rf_rate)

    # Drawdown arrays
    b_cm = np.maximum.accumulate(baseline_vals)
    b_dd = (baseline_vals - b_cm) / np.maximum(b_cm, 1e-12) * 100
    d_cm = np.maximum.accumulate(blend_vals)
    d_dd = (blend_vals - d_cm) / np.maximum(d_cm, 1e-12) * 100

    return {
        "baseline": b_stats,
        "blend": d_stats,
        "delta": {
            "cagr": d_stats["cagr"] - b_stats["cagr"],
            "vol": d_stats["vol"] - b_stats["vol"],
            "sharpe": d_stats["sharpe"] - b_stats["sharpe"],
            "max_dd": d_stats["max_dd"] - b_stats["max_dd"],
        },
        "growth_baseline": pd.DataFrame({"date": dates, "value": baseline_vals}),
        "growth_blend": pd.DataFrame({"date": dates, "value": blend_vals}),
        "drawdown_baseline": pd.DataFrame({"date": dates, "drawdown": b_dd}),
        "drawdown_blend": pd.DataFrame({"date": dates, "drawdown": d_dd}),
    }
