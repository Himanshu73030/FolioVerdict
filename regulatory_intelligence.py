"""Portfolio liquidity, holdings-overlap, and Indian market-regime analytics.

Seed liquidity and holdings records are illustrative starting points, not
regulatory disclosures. Replace them with published factsheet data when known.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from quant_engine import rate_funds


LIQUIDITY_COLUMNS = [
    "fund_name",
    "aum_cr",
    "days_to_liquidate_25pct",
    "days_to_liquidate_50pct",
    "cash_and_equivalents_pct",
    "small_mid_cap_exposure_pct",
    "top_10_investor_concentration_pct",
]

LIQUIDITY_DEFAULTS = {
    122639: (96_000, 2.1, 4.8, 4.7, 28.0, 17.0),
    118955: (78_000, 1.8, 4.1, 5.2, 24.0, 20.0),
    120843: (24_500, 3.8, 9.2, 3.5, 39.0, 25.0),
    120166: (45_000, 2.4, 5.7, 4.1, 27.0, 19.0),
    120662: (19_500, 2.8, 6.8, 5.6, 34.0, 22.0),
    133839: (7_200, 3.3, 8.4, 6.0, 42.0, 28.0),
}

_STOCKS = [
    ("HDFCBANK", "HDFC Bank", "Financials"),
    ("ICICIBANK", "ICICI Bank", "Financials"),
    ("RELIANCE", "Reliance Industries", "Energy"),
    ("INFY", "Infosys", "Information Technology"),
    ("LT", "Larsen & Toubro", "Industrials"),
    ("AXISBANK", "Axis Bank", "Financials"),
    ("BHARTIARTL", "Bharti Airtel", "Telecommunications"),
    ("SBIN", "State Bank of India", "Financials"),
    ("TCS", "Tata Consultancy Services", "Information Technology"),
    ("ITC", "ITC", "Consumer Staples"),
    ("KOTAKBANK", "Kotak Mahindra Bank", "Financials"),
    ("BAJFINANCE", "Bajaj Finance", "Financials"),
    ("SUNPHARMA", "Sun Pharmaceutical", "Healthcare"),
    ("NTPC", "NTPC", "Utilities"),
    ("M&M", "Mahindra & Mahindra", "Consumer Discretionary"),
]

# Illustrative percentages in the stock order above; cash/others fills to 100%.
_HOLDING_WEIGHTS = {
    "Parag Parikh Flexi Cap Fund - Direct Growth": [7.4, 4.6, 8.0, 5.8, 3.1, 2.6, 4.2, 2.0, 2.8, 3.1, 1.7, 2.5, 2.4, 1.2, 1.4],
    "HDFC Flexi Cap Fund - Direct Growth": [8.6, 6.2, 6.0, 4.7, 4.4, 4.1, 3.0, 3.5, 3.2, 2.8, 2.5, 2.4, 2.1, 1.7, 2.0],
    "Quant Flexi Cap Fund - Direct Growth": [5.0, 4.8, 7.2, 4.4, 5.2, 3.6, 3.5, 3.4, 2.9, 2.4, 2.0, 3.7, 2.3, 2.7, 3.1],
    "Kotak Flexicap Fund - Direct Growth": [7.0, 5.8, 5.4, 4.2, 4.7, 3.8, 2.6, 3.3, 3.1, 3.0, 2.9, 2.4, 2.0, 1.8, 2.2],
    "UTI Flexi Cap Fund - Direct Growth": [7.9, 5.9, 5.8, 4.5, 4.3, 3.7, 3.0, 3.4, 3.3, 2.7, 2.6, 2.1, 2.2, 2.0, 2.3],
    "PGIM India Flexi Cap Fund - Direct Growth": [6.3, 4.7, 6.9, 5.5, 4.2, 3.0, 3.8, 2.9, 3.7, 2.3, 1.8, 2.7, 2.0, 1.9, 2.5],
}

HISTORICAL_REGIMES = {
    "COVID-19 Crash & Liquidity Shock": ("2020-01-15", "2020-04-30"),
    "Post-COVID Bull Run": ("2020-05-01", "2021-10-18"),
    "2022 Rate-Hike & Geopolitical Consolidation (Sideways/Bear)": ("2021-10-19", "2023-03-31"),
    "2023–2024 Broad-Based Mid/Small-Cap Bull Phase": ("2023-04-01", "2024-09-27"),
    "Late-2024–2025 Valuation Correction & Consolidation": ("2024-09-28", "2025-06-30"),
}
MONTHLY_REGIMES = ("All Bull Months", "All Bear Months", "All Sideways Months")


def _liquidity_timing_score(days: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(days, errors="coerce").clip(lower=0)
    scores = np.select(
        [numeric <= 1, numeric <= 3, numeric <= 15, numeric <= 30],
        [100, 100 - (numeric - 1) * 2.5, 95 - (numeric - 3) * (45 / 12), 50 - (numeric - 15) * (48 / 15)],
        default=2 * np.exp(-(numeric - 30) / 15),
    )
    return pd.Series(np.clip(scores, 0, 100), index=days.index).fillna(0.0)


def default_liquidity_metadata(peer_pool: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Build illustrative editable disclosures for the current peer pool."""
    rows = []
    for fund in peer_pool:
        code = int(fund.get("scheme_code", -1))
        defaults = LIQUIDITY_DEFAULTS.get(code, (np.nan, np.nan, np.nan, np.nan, np.nan, np.nan))
        rows.append(
            {
                "scheme_code": code,
                "fund_name": str(fund.get("scheme_name", f"Scheme {code}")),
                "aum_cr": defaults[0],
                "days_to_liquidate_25pct": defaults[1],
                "days_to_liquidate_50pct": defaults[2],
                "cash_and_equivalents_pct": defaults[3],
                "small_mid_cap_exposure_pct": defaults[4],
                "top_10_investor_concentration_pct": defaults[5],
            }
        )
    return pd.DataFrame(rows, columns=["scheme_code", *LIQUIDITY_COLUMNS])


def compute_sebi_liquidity_scores(metadata: pd.DataFrame) -> pd.DataFrame:
    """Score liquidation timing, cash buffer, and investor concentration."""
    if metadata is None or metadata.empty:
        return pd.DataFrame(columns=[*LIQUIDITY_COLUMNS, "t50_score", "t25_score", "cash_buffer_score", "liquidity_score", "stress_tier"])
    scored = metadata.copy()
    for column in LIQUIDITY_COLUMNS[1:]:
        if column not in scored:
            scored[column] = np.nan
        scored[column] = pd.to_numeric(scored[column], errors="coerce")
    scored["t50_score"] = _liquidity_timing_score(scored["days_to_liquidate_50pct"])
    scored["t25_score"] = _liquidity_timing_score(scored["days_to_liquidate_25pct"])
    cash = scored["cash_and_equivalents_pct"].fillna(0).clip(lower=0)
    concentration = scored["top_10_investor_concentration_pct"].fillna(50).clip(0, 100)
    cash_buffer = (100 - (cash - 6.5).abs() * 8).clip(0, 100)
    concentration_score = (100 - concentration * 1.8).clip(0, 100)
    scored["cash_buffer_score"] = cash_buffer * 0.6 + concentration_score * 0.4
    scored["liquidity_score"] = (
        scored["t50_score"] * 0.50
        + scored["t25_score"] * 0.30
        + scored["cash_buffer_score"] * 0.20
    ).clip(0, 100)
    days = scored["days_to_liquidate_50pct"]
    scored["stress_tier"] = np.select(
        [days < 5, days <= 15],
        ["🟢 High Liquidity", "🟡 Moderate Liquidity"],
        default="🔴 High Redemption Tail-Risk",
    )
    return scored


def apply_illiquidity_penalty(
    rated_funds: pd.DataFrame,
    metadata: pd.DataFrame,
    enabled: bool = True,
    threshold_days: float = 10.0,
    max_penalty: float = 15.0,
) -> pd.DataFrame:
    """Return ratings with optional score deductions, without changing quant_engine."""
    if rated_funds is None or rated_funds.empty:
        return rated_funds.copy() if rated_funds is not None else pd.DataFrame()
    scored = compute_sebi_liquidity_scores(metadata)
    result = rated_funds.copy()
    result["unadjusted_composite_score"] = pd.to_numeric(result["composite_score"], errors="coerce")
    result["liquidity_score"] = np.nan
    result["days_to_liquidate_50pct"] = np.nan
    result["stress_tier"] = "N/A"
    if not scored.empty:
        lookup_key = "scheme_code" if "scheme_code" in result and "scheme_code" in scored else "fund_name"
        left_key = "scheme_code" if lookup_key == "scheme_code" else "scheme_name"
        right_key = "scheme_code" if lookup_key == "scheme_code" else "fund_name"
        columns = [right_key, "liquidity_score", "days_to_liquidate_50pct", "stress_tier"]
        joined = result[[left_key]].merge(scored[columns], left_on=left_key, right_on=right_key, how="left")
        result["liquidity_score"] = joined["liquidity_score"].to_numpy()
        result["days_to_liquidate_50pct"] = joined["days_to_liquidate_50pct"].to_numpy()
        result["stress_tier"] = joined["stress_tier"].fillna("N/A").to_numpy()
    result["illiquidity_penalty"] = 0.0
    if enabled:
        days = pd.to_numeric(result["days_to_liquidate_50pct"], errors="coerce")
        excess = (days - float(threshold_days)).clip(lower=0)
        severity = (excess / max(1.0, 30.0 - float(threshold_days))).clip(0, 1)
        result["illiquidity_penalty"] = (severity * float(np.clip(max_penalty, 0, 15))).fillna(0.0)
    result["composite_score"] = (result["unadjusted_composite_score"] - result["illiquidity_penalty"]).clip(0, 100)
    result["percentile_rank"] = result["composite_score"].rank(pct=True, method="average")
    percentile = result["percentile_rank"]
    result["star_rating"] = np.select(
        [percentile >= 0.85, percentile >= 0.65, percentile >= 0.35, percentile >= 0.15],
        [5, 4, 3, 2],
        default=1,
    ).astype(int)
    result["star_display"] = result["star_rating"].map(lambda value: "★" * value + "☆" * (5 - value))
    return result.sort_values("composite_score", ascending=False).reset_index(drop=True)


def _canonical_fund_name(name: str) -> str | None:
    text = str(name).lower()
    aliases = {
        "parag parikh": "Parag Parikh Flexi Cap Fund - Direct Growth",
        "hdfc flexi": "HDFC Flexi Cap Fund - Direct Growth",
        "quant flexi": "Quant Flexi Cap Fund - Direct Growth",
        "kotak flexi": "Kotak Flexicap Fund - Direct Growth",
        "uti flexi": "UTI Flexi Cap Fund - Direct Growth",
        "pgim india": "PGIM India Flexi Cap Fund - Direct Growth",
    }
    return next((canonical for token, canonical in aliases.items() if token in text), None)


def default_holdings_for_peer_pool(peer_pool: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Return illustrative holdings rows for known default peers only."""
    rows = []
    for fund in peer_pool:
        actual_name = str(fund.get("scheme_name", ""))
        canonical = _canonical_fund_name(actual_name)
        if canonical is None:
            continue
        weights = _HOLDING_WEIGHTS[canonical]
        equity_total = sum(weights)
        for stock, weight in zip(_STOCKS, weights):
            if weight <= 0:
                continue
            ticker, stock_name, sector = stock
            rows.append({"fund_name": actual_name, "ticker": ticker, "stock_name": stock_name, "sector": sector, "weight_pct": weight})
        rows.append({"fund_name": actual_name, "ticker": "CASH", "stock_name": "Cash / Others", "sector": "Cash", "weight_pct": max(0.0, 100.0 - equity_total)})
    return pd.DataFrame(rows, columns=["fund_name", "ticker", "stock_name", "sector", "weight_pct"])


def parse_uploaded_holdings_csv(uploaded_file: Any) -> pd.DataFrame:
    """Parse and validate a custom holdings factsheet CSV."""
    required = {"fund_name", "ticker", "stock_name", "sector", "weight_pct"}
    if uploaded_file is None:
        return pd.DataFrame(columns=sorted(required))
    frame = pd.read_csv(uploaded_file)
    frame.columns = [str(column).strip().lower() for column in frame.columns]
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError("CSV missing required columns: " + ", ".join(sorted(missing)))
    frame = frame[list(sorted(required))].copy()
    for column in ("fund_name", "ticker", "stock_name", "sector"):
        frame[column] = frame[column].fillna("").astype(str).str.strip()
    frame["ticker"] = frame["ticker"].str.upper()
    frame["weight_pct"] = pd.to_numeric(frame["weight_pct"], errors="coerce")
    frame = frame.dropna(subset=["weight_pct"])
    frame = frame.loc[(frame["fund_name"] != "") & (frame["ticker"] != "") & (frame["weight_pct"] >= 0)]
    return frame.reset_index(drop=True)


def _clean_holdings(holdings_df: pd.DataFrame) -> pd.DataFrame:
    required = {"fund_name", "ticker", "stock_name", "sector", "weight_pct"}
    if holdings_df is None or holdings_df.empty or not required.issubset(holdings_df.columns):
        return pd.DataFrame(columns=sorted(required))
    frame = holdings_df[list(sorted(required))].copy()
    frame["weight_pct"] = pd.to_numeric(frame["weight_pct"], errors="coerce")
    frame = frame.dropna(subset=["weight_pct"])
    frame = frame.loc[frame["weight_pct"] >= 0]
    frame["ticker"] = frame["ticker"].astype(str).str.upper().str.strip()
    frame["fund_name"] = frame["fund_name"].astype(str).str.strip()
    frame = frame.groupby(["fund_name", "ticker", "stock_name", "sector"], as_index=False)["weight_pct"].sum()
    return frame


def compute_holdings_overlap(holdings_df: pd.DataFrame) -> pd.DataFrame:
    """Compute exact pairwise intersection of weights for every common ticker."""
    frame = _clean_holdings(holdings_df)
    funds = sorted(frame["fund_name"].unique())
    matrix = pd.DataFrame(0.0, index=funds, columns=funds)
    for fund_a in funds:
        a = frame.loc[frame["fund_name"] == fund_a].groupby("ticker")["weight_pct"].sum()
        for fund_b in funds:
            if fund_a == fund_b:
                matrix.loc[fund_a, fund_b] = 100.0
                continue
            b = frame.loc[frame["fund_name"] == fund_b].groupby("ticker")["weight_pct"].sum()
            common = a.index.intersection(b.index)
            matrix.loc[fund_a, fund_b] = float(sum(min(a[ticker], b[ticker]) for ticker in common))
    return matrix.clip(0, 100)


def common_stocks_breakdown(
    holdings_df: pd.DataFrame, fund_a: str, fund_b: str
) -> pd.DataFrame:
    """Return common ticker weights and their exact intersection contribution."""
    frame = _clean_holdings(holdings_df)
    a = frame.loc[frame["fund_name"] == fund_a, ["ticker", "stock_name", "sector", "weight_pct"]].rename(columns={"weight_pct": "weight_in_A (%)"})
    b = frame.loc[frame["fund_name"] == fund_b, ["ticker", "weight_pct"]].rename(columns={"weight_pct": "weight_in_B (%)"})
    merged = a.merge(b, on="ticker", how="inner")
    if merged.empty:
        return pd.DataFrame(columns=["ticker", "stock_name", "sector", "weight_in_A (%)", "weight_in_B (%)", "overlapping_weight (%)"])
    merged["overlapping_weight (%)"] = merged[["weight_in_A (%)", "weight_in_B (%)"]].min(axis=1)
    return merged.sort_values("overlapping_weight (%)", ascending=False).reset_index(drop=True)


def calculate_portfolio_diversification_score(
    selected_funds: Sequence[str], fund_allocations: Mapping[str, float], holdings_df: pd.DataFrame
) -> dict[str, Any]:
    """Aggregate a basket's equity exposure, HHI inverse, top-ten, and sectors."""
    frame = _clean_holdings(holdings_df)
    selected = list(dict.fromkeys(str(name) for name in selected_funds))
    allocations = {name: max(0.0, float(fund_allocations.get(name, 0.0))) for name in selected}
    alloc_total = sum(allocations.values())
    if not selected or alloc_total <= 0 or frame.empty:
        return {
            "effective_number_of_constituents": 0.0,
            "aggregate_top10_concentration_pct": 0.0,
            "sector_exposure": pd.DataFrame(columns=["sector", "weight_pct"]),
            "diversification_score": 0.0,
            "combined_holdings": pd.DataFrame(columns=["ticker", "stock_name", "sector", "weight_pct"]),
        }
    allocations = {name: value / alloc_total for name, value in allocations.items()}
    combined_rows = []
    for fund_name, allocation in allocations.items():
        fund_rows = frame.loc[(frame["fund_name"] == fund_name) & (frame["ticker"] != "CASH")].copy()
        total_equity = fund_rows["weight_pct"].sum()
        if total_equity <= 0:
            continue
        fund_rows["portfolio_weight"] = fund_rows["weight_pct"] / total_equity * allocation
        combined_rows.append(fund_rows)
    if not combined_rows:
        return {
            "effective_number_of_constituents": 0.0,
            "aggregate_top10_concentration_pct": 0.0,
            "sector_exposure": pd.DataFrame(columns=["sector", "weight_pct"]),
            "diversification_score": 0.0,
            "combined_holdings": pd.DataFrame(columns=["ticker", "stock_name", "sector", "weight_pct"]),
        }
    combined = pd.concat(combined_rows, ignore_index=True)
    combined = combined.groupby(["ticker", "stock_name", "sector"], as_index=False)["portfolio_weight"].sum()
    combined["weight_pct"] = combined["portfolio_weight"] * 100
    hhi = float(np.square(combined["portfolio_weight"]).sum())
    effective = 1 / hhi if hhi > 0 else 0.0
    top10 = float(combined.nlargest(10, "weight_pct")["weight_pct"].sum())
    score = float(np.clip((1 - hhi) * 100, 0, 100))
    sectors = combined.groupby("sector", as_index=False)["weight_pct"].sum().sort_values("weight_pct", ascending=False)
    return {
        "effective_number_of_constituents": effective,
        "aggregate_top10_concentration_pct": top10,
        "sector_exposure": sectors.reset_index(drop=True),
        "diversification_score": score,
        "combined_holdings": combined.sort_values("weight_pct", ascending=False).reset_index(drop=True),
    }


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_nifty_benchmark(start_date: str, end_date: str) -> pd.DataFrame:
    """Fetch Nifty 50 daily close data; an empty frame signals offline fallback."""
    try:
        import yfinance as yf

        data = yf.download("^NSEI", start=start_date, end=end_date, progress=False, auto_adjust=True, threads=False)
        if data is None or data.empty:
            return pd.DataFrame(columns=["date", "close"])
        close = data["Close"] if "Close" in data else data.iloc[:, 0]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        frame = pd.DataFrame({"date": pd.to_datetime(close.index).tz_localize(None), "close": pd.to_numeric(close, errors="coerce").to_numpy()})
        return frame.dropna().sort_values("date").reset_index(drop=True)
    except Exception:
        return pd.DataFrame(columns=["date", "close"])


def classify_nifty_months(benchmark_df: pd.DataFrame) -> pd.DataFrame:
    """Classify calendar months as bull (>2%), bear (<-2%), or sideways."""
    if benchmark_df is None or benchmark_df.empty or not {"date", "close"}.issubset(benchmark_df.columns):
        return pd.DataFrame(columns=["month", "monthly_return_pct", "regime"])
    frame = benchmark_df[["date", "close"]].copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame["close"] = pd.to_numeric(frame["close"], errors="coerce")
    frame = frame.dropna().sort_values("date").set_index("date")
    monthly_close = frame["close"].resample("ME").last()
    monthly_return = monthly_close.pct_change() * 100
    result = monthly_return.dropna().rename("monthly_return_pct").reset_index()
    result["month"] = result["date"].dt.to_period("M")
    result["regime"] = np.select(
        [result["monthly_return_pct"] > 2.0, result["monthly_return_pct"] < -2.0],
        ["Bull", "Bear/Crash"],
        default="Sideways",
    )
    return result[["month", "monthly_return_pct", "regime"]]


def _clean_nav(history: pd.DataFrame) -> pd.DataFrame:
    if history is None or history.empty or not {"date", "nav"}.issubset(history.columns):
        return pd.DataFrame(columns=["date", "nav"])
    frame = history[["date", "nav"]].copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame["nav"] = pd.to_numeric(frame["nav"], errors="coerce")
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna().sort_values("date")
    return frame.loc[frame["nav"] > 0].drop_duplicates("date", keep="last").reset_index(drop=True)


def _synthetic_benchmark(histories: Mapping[int, pd.DataFrame]) -> pd.DataFrame:
    return_frames = []
    for history in histories.values():
        frame = _clean_nav(history)
        if len(frame) >= 2:
            series = frame.set_index("date")["nav"].pct_change().rename("return")
            return_frames.append(series)
    if not return_frames:
        return pd.DataFrame(columns=["date", "close"])
    average_returns = pd.concat(return_frames, axis=1).median(axis=1).fillna(0.0)
    close = (1 + average_returns).cumprod() * 10_000
    return pd.DataFrame({"date": close.index, "close": close.to_numpy()}).reset_index(drop=True)


def _capture_ratios(fund_history: pd.DataFrame, benchmark_df: pd.DataFrame) -> tuple[float, float]:
    fund = _clean_nav(fund_history)
    benchmark = benchmark_df.copy()
    if fund.empty or benchmark.empty:
        return float("nan"), float("nan")
    benchmark["date"] = pd.to_datetime(benchmark["date"], errors="coerce")
    benchmark["close"] = pd.to_numeric(benchmark["close"], errors="coerce")
    benchmark = benchmark.dropna().sort_values("date").set_index("date")["close"]
    fund_monthly = fund.set_index("date")["nav"].resample("ME").last().pct_change().rename("fund")
    benchmark_monthly = benchmark.resample("ME").last().pct_change().rename("benchmark")
    aligned = pd.concat([fund_monthly, benchmark_monthly], axis=1).dropna()

    def ratio(mask: pd.Series) -> float:
        subset = aligned.loc[mask]
        if subset.empty:
            return float("nan")
        fund_compound = float(np.prod(1 + subset["fund"]) - 1)
        benchmark_compound = float(np.prod(1 + subset["benchmark"]) - 1)
        if abs(benchmark_compound) < 1e-12:
            return float("nan")
        return fund_compound / benchmark_compound * 100

    return ratio(aligned["benchmark"] > 0.02), ratio(aligned["benchmark"] < -0.02)


def evaluate_funds_by_regime(
    histories: Mapping[int, pd.DataFrame],
    peer_pool: Sequence[Mapping[str, Any]],
    weights: Mapping[str, float],
    regime_name: str,
    benchmark_df: pd.DataFrame | None = None,
    custom_start: Any = None,
    custom_end: Any = None,
    rf_rate: float = 0.068,
) -> dict[str, Any]:
    """Re-rate funds only within the selected historical or monthly regime."""
    benchmark_source = "Nifty 50 (^NSEI)"
    benchmark = benchmark_df.copy() if benchmark_df is not None else pd.DataFrame()
    if benchmark.empty:
        benchmark = _synthetic_benchmark(histories)
        benchmark_source = "Synthetic peer median benchmark (Nifty unavailable)"
    if not benchmark.empty:
        benchmark["date"] = pd.to_datetime(benchmark["date"], errors="coerce")
        benchmark = benchmark.dropna(subset=["date", "close"]).sort_values("date")
    monthly = classify_nifty_months(benchmark)
    monthly_bucket = regime_name in MONTHLY_REGIMES
    selected_periods: set[pd.Period] | None = None
    start = end = None
    if regime_name in HISTORICAL_REGIMES:
        start, end = map(pd.Timestamp, HISTORICAL_REGIMES[regime_name])
    elif regime_name == "Custom Date Window":
        if custom_start is None or custom_end is None:
            return {"results": pd.DataFrame(), "benchmark_source": benchmark_source, "error": "Choose both custom dates."}
        start, end = pd.Timestamp(custom_start), pd.Timestamp(custom_end)
        if end < start:
            return {"results": pd.DataFrame(), "benchmark_source": benchmark_source, "error": "End date must be on or after start date."}
    elif monthly_bucket:
        bucket_name = {"All Bull Months": "Bull", "All Bear Months": "Bear/Crash", "All Sideways Months": "Sideways"}[regime_name]
        selected_periods = set(monthly.loc[monthly["regime"] == bucket_name, "month"])
    else:
        return {"results": pd.DataFrame(), "benchmark_source": benchmark_source, "error": "Unknown market regime."}

    benchmark_months = monthly.set_index("month")["regime"] if not monthly.empty else pd.Series(dtype=str)
    rows = []
    peer_by_code = {int(fund["scheme_code"]): fund for fund in peer_pool}
    for code, fund in peer_by_code.items():
        full_history = _clean_nav(histories.get(code, pd.DataFrame()))
        if full_history.empty:
            continue
        if monthly_bucket:
            periods = full_history["date"].dt.to_period("M")
            selected = full_history.loc[periods.isin(selected_periods)].copy()
        else:
            selected = full_history.loc[full_history["date"].between(start, end)].copy()
        if len(selected) < 2:
            continue
        nav = selected["nav"].astype(float)
        daily_return = nav.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
        total_return = float(nav.iloc[-1] / nav.iloc[0] - 1)
        duration_days = max(1, (selected["date"].iloc[-1] - selected["date"].iloc[0]).days)
        duration_years = duration_days / 365.25
        if monthly_bucket and selected_periods is not None:
            active_months = max(1, len(set(selected["date"].dt.to_period("M"))))
            duration_years = active_months / 12
        annualized_return = (1 + total_return) ** (1 / duration_years) - 1 if duration_years >= 0.5 and total_return > -1 else total_return
        volatility_decimal = float(daily_return.std() * np.sqrt(252)) if len(daily_return) > 1 else np.nan
        downside = np.minimum(0, daily_return.to_numpy() - rf_rate / 252)
        downside_deviation = float(np.sqrt(np.mean(downside**2)) * np.sqrt(252)) if len(downside) else np.nan
        sharpe = (annualized_return - rf_rate) / volatility_decimal if volatility_decimal and np.isfinite(volatility_decimal) else np.nan
        sortino = (annualized_return - rf_rate) / downside_deviation if downside_deviation and np.isfinite(downside_deviation) else np.nan
        drawdown = (nav - nav.cummax()) / nav.cummax()
        upside, downside_capture = _capture_ratios(full_history, benchmark)
        rows.append(
            {
                "scheme_code": code,
                "scheme_name": str(fund.get("scheme_name", f"Scheme {code}")),
                "expense_ratio": float(fund.get("expense_ratio", 0.0)),
                "regime_annualized_return": annualized_return * 100,
                "regime_cumulative_return": total_return * 100,
                "regime_volatility": volatility_decimal * 100 if np.isfinite(volatility_decimal) else np.nan,
                "regime_sharpe": sharpe,
                "regime_sortino": sortino,
                "regime_max_drawdown": abs(float(drawdown.min())) * 100,
                "upside_capture_ratio": upside,
                "downside_capture_ratio": downside_capture,
                "rolling_return": annualized_return * 100,
                "sharpe": sharpe,
                "sortino": sortino,
                "max_drawdown": abs(float(drawdown.min())) * 100,
                "regime_months": len(set(selected["date"].dt.to_period("M"))),
            }
        )
    if not rows:
        return {"results": pd.DataFrame(), "benchmark_source": benchmark_source, "error": "No funds have enough NAV observations in this regime."}
    rated = rate_funds(pd.DataFrame(rows), weights)
    rated = rated.rename(columns={"star_rating": "regime_star_rating", "star_display": "regime_star_display"})
    return {
        "results": rated,
        "benchmark_source": benchmark_source,
        "monthly_classification": monthly,
        "selected_months": len(selected_periods) if selected_periods is not None else None,
        "error": None,
    }