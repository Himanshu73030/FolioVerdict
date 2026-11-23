"""Financial metrics and peer-relative mutual fund ratings."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

TRADING_DAYS = 252
ROLLING_WINDOW = 3 * TRADING_DAYS
SCORING_COLUMNS = (
    "rolling_return",
    "sharpe",
    "sortino",
    "max_drawdown",
    "expense_ratio",
)
HIGHER_IS_BETTER = {"rolling_return", "sharpe", "sortino"}
SCORE_COLUMNS = {
    "rolling_return": "score_return",
    "sharpe": "score_sharpe",
    "sortino": "score_sortino",
    "max_drawdown": "score_drawdown_protection",
    "expense_ratio": "score_low_cost",
}


def calculate_fund_metrics(nav: pd.Series, rf_rate: float = 0.068) -> dict[str, float]:
    """Calculate annualized performance and risk metrics from a NAV series."""
    clean_nav = pd.to_numeric(pd.Series(nav), errors="coerce")
    clean_nav = clean_nav.replace([np.inf, -np.inf], np.nan).dropna()
    clean_nav = clean_nav.loc[clean_nav > 0]
    daily_returns = clean_nav.pct_change().replace([np.inf, -np.inf], np.nan).dropna()

    metrics = {
        "annualized_return": np.nan,
        "rolling_return": np.nan,
        "volatility": np.nan,
        "sharpe": np.nan,
        "sortino": np.nan,
        "max_drawdown": np.nan,
    }
    if clean_nav.size < 2 or daily_returns.empty:
        return metrics

    elapsed_years = daily_returns.size / TRADING_DAYS
    if elapsed_years <= 0:
        return metrics

    total_growth = clean_nav.iloc[-1] / clean_nav.iloc[0]
    annualized_return = total_growth ** (1 / elapsed_years) - 1
    annualized_volatility = daily_returns.std() * np.sqrt(TRADING_DAYS)
    downside_diff = np.minimum(0, daily_returns - rf_rate / TRADING_DAYS)
    downside_deviation = np.sqrt(np.mean(downside_diff**2)) * np.sqrt(TRADING_DAYS)

    rolling_cagr = (clean_nav / clean_nav.shift(ROLLING_WINDOW)) ** (1 / 3) - 1
    valid_rolling_cagr = rolling_cagr.replace([np.inf, -np.inf], np.nan).dropna()
    if not valid_rolling_cagr.empty:
        rolling_return = float(valid_rolling_cagr.mean() * 100)
    elif 1 <= elapsed_years < 3:
        rolling_return = float(annualized_return * 100)
    else:
        rolling_return = np.nan

    if annualized_volatility > 0:
        sharpe = (annualized_return - rf_rate) / annualized_volatility
    else:
        sharpe = np.nan
    if downside_deviation > 0:
        sortino = (annualized_return - rf_rate) / downside_deviation
    else:
        sortino = np.nan

    drawdown = (clean_nav - clean_nav.cummax()) / clean_nav.cummax()
    metrics.update(
        {
            "annualized_return": float(annualized_return),
            "rolling_return": rolling_return,
            "volatility": float(annualized_volatility * 100),
            "sharpe": float(sharpe),
            "sortino": float(sortino),
            "max_drawdown": float(abs(drawdown.min()) * 100),
        }
    )
    return metrics


def _clean_nav_series(nav: pd.Series | Mapping[str, pd.Series] | list | np.ndarray) -> pd.Series:
    """Return a clean positive NAV series, sorted ascending by date or observation index."""
    if nav is None:
        return pd.Series(dtype=float)
    series = pd.Series(nav)
    if series.empty:
        return pd.Series(dtype=float)
    numeric = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)
    numeric = numeric.dropna()
    return numeric.loc[numeric > 0].sort_index()


def calculate_jensen_alpha_beta(
    fund_nav: pd.Series,
    benchmark_nav: pd.Series,
    risk_free_rate: float = 0.068,
) -> dict[str, float]:
    """Estimate beta and Jensen's alpha using aligned monthly excess returns."""
    fund = _clean_nav_series(fund_nav)
    benchmark = _clean_nav_series(benchmark_nav)
    if fund.empty or benchmark.empty:
        return {"beta": np.nan, "jensens_alpha": np.nan}

    aligned = pd.concat({"fund": fund, "benchmark": benchmark}, axis=1).dropna()
    if aligned.empty or len(aligned) < 3:
        return {"beta": np.nan, "jensens_alpha": np.nan}

    monthly_fund = aligned["fund"].pct_change().dropna()
    monthly_benchmark = aligned["benchmark"].pct_change().dropna()
    monthly = pd.concat({"fund": monthly_fund, "benchmark": monthly_benchmark}, axis=1).dropna()
    if monthly.empty or monthly["benchmark"].var(ddof=1) < 1e-12:
        return {"beta": np.nan, "jensens_alpha": np.nan}

    rf_monthly = (1 + float(risk_free_rate)) ** (1 / 12) - 1
    excess_fund = monthly["fund"] - rf_monthly
    excess_benchmark = monthly["benchmark"] - rf_monthly

    beta = float(
        np.cov(monthly["fund"], monthly["benchmark"], ddof=1)[0, 1]
        / np.var(monthly["benchmark"], ddof=1)
    )
    alpha_monthly = float(np.mean(excess_fund - beta * excess_benchmark))
    jensen_alpha = alpha_monthly * 12 * 100
    return {"beta": beta, "jensens_alpha": jensen_alpha}


def _rolling_36_month_annualized_returns(nav: pd.Series) -> pd.Series:
    """Compute 3-year rolling annualized returns from a NAV series."""
    clean = _clean_nav_series(nav).sort_index()
    if clean.empty:
        return pd.Series(dtype=float)

    monthly = clean.resample("ME").last().dropna()
    if len(monthly) >= 37:
        window_size = 36
        values = monthly
        index_name = "month"
    else:
        window_size = min(36, len(clean) - 1)
        values = clean
        index_name = "date"

    if len(values) <= window_size:
        return pd.Series(dtype=float)

    windows = []
    dates = []
    for end_index in range(window_size, len(values) + 1):
        window = values.iloc[end_index - window_size : end_index]
        if len(window) < window_size:
            continue
        start_nav = float(window.iloc[0])
        end_nav = float(window.iloc[-1])
        if start_nav <= 0 or end_nav <= 0:
            continue
        total_return = end_nav / start_nav - 1
        years = 3.0 if index_name == "month" else max((window.index[-1] - window.index[0]).days / 365.25, 1e-3)
        annualized = (1 + total_return) ** (1 / years) - 1
        windows.append(annualized)
        dates.append(window.index[-1])
    return pd.Series(windows, index=dates, dtype=float)


def calculate_rolling_beat_rate(
    fund_nav: pd.Series,
    peer_navs: Mapping[str, pd.Series],
) -> dict[str, float | bool]:
    """Percentage of 3-year rolling windows where the fund beats the peer median."""
    fund = _rolling_36_month_annualized_returns(fund_nav)
    if fund.empty:
        return {"beat_rate_pct": np.nan, "high_consistency": False, "windows_compared": 0}

    peer_windows = []
    for competitor_nav in peer_navs.values():
        windows = _rolling_36_month_annualized_returns(competitor_nav)
        if not windows.empty and len(windows) == len(fund):
            peer_windows.append(windows.to_numpy())
    if not peer_windows:
        return {"beat_rate_pct": np.nan, "high_consistency": False, "windows_compared": 0}

    medians = np.median(np.vstack(peer_windows), axis=0)
    comparisons = fund.to_numpy() > medians
    beat_rate = float(np.mean(comparisons) * 100) if len(comparisons) else np.nan
    return {
        "beat_rate_pct": beat_rate,
        "high_consistency": bool(np.isfinite(beat_rate) and beat_rate > 70.0),
        "windows_compared": int(len(comparisons)),
    }


def calculate_capture_ratios(
    fund_nav: pd.Series,
    benchmark_nav: pd.Series,
) -> dict[str, float]:
    """Measure how much of the benchmark's upside/downside the fund captures."""
    fund = _clean_nav_series(fund_nav).sort_index()
    benchmark = _clean_nav_series(benchmark_nav).sort_index()
    if fund.empty or benchmark.empty:
        return {"upside_capture": np.nan, "downside_capture": np.nan}

    monthly = pd.concat({"fund": fund, "benchmark": benchmark}, axis=1).dropna()
    if monthly.empty:
        return {"upside_capture": np.nan, "downside_capture": np.nan}

    monthly = monthly.resample("ME").last().dropna()
    monthly_returns = monthly.pct_change().dropna()
    if monthly_returns.empty:
        return {"upside_capture": np.nan, "downside_capture": np.nan}

    positive = monthly_returns.loc[monthly_returns["benchmark"] > 0]
    negative = monthly_returns.loc[monthly_returns["benchmark"] < 0]

    def _capture_ratio(frame: pd.DataFrame) -> float:
        if frame.empty:
            return np.nan
        fund_compound = float((1 + frame["fund"]).prod() - 1)
        benchmark_compound = float((1 + frame["benchmark"]).prod() - 1)
        if np.isclose(benchmark_compound, 0.0):
            return np.nan
        return fund_compound / benchmark_compound * 100

    return {
        "upside_capture": _capture_ratio(positive),
        "downside_capture": _capture_ratio(negative),
    }


def calculate_ulcer_index(nav: pd.Series) -> float:
    """Calculate the standard Ulcer Index from percentage drawdowns."""
    clean = _clean_nav_series(nav).sort_index()
    if clean.empty or len(clean) < 2:
        return np.nan
    drawdown = (clean / clean.cummax() - 1).clip(lower=0) * 100
    return float(np.sqrt(np.mean(drawdown**2)))


def calculate_drawdown_recovery(nav: pd.Series) -> dict[str, float | bool]:
    """Return recovery days and whether the fund returned to the prior peak."""
    clean = _clean_nav_series(nav).sort_index()
    if clean.empty or len(clean) < 2:
        return {"recovery_days": np.nan, "recovered": False, "ulcer_index": np.nan}

    drawdown = clean / clean.cummax() - 1
    trough_index = drawdown.idxmin()
    peak_before_trough = float(clean.loc[:trough_index].cummax().iloc[-1])
    if np.isclose(peak_before_trough, 0.0):
        return {"recovery_days": np.nan, "recovered": False, "ulcer_index": calculate_ulcer_index(clean)}

    future = clean.loc[trough_index:]
    recovery_index = future.index[(future >= peak_before_trough).to_numpy()]
    recovered = bool(len(recovery_index) > 0)
    if not recovered:
        return {"recovery_days": np.nan, "recovered": False, "ulcer_index": calculate_ulcer_index(clean)}

    recovery_date = recovery_index[0]
    recovery_days = float(len(pd.bdate_range(trough_index, recovery_date))) - 1
    if not np.isfinite(recovery_days) or recovery_days < 0:
        recovery_days = np.nan

    return {
        "recovery_days": recovery_days,
        "recovered": True,
        "ulcer_index": calculate_ulcer_index(clean),
    }


def normalize_weights(weights: Mapping[str, float]) -> dict[str, float]:
    """Normalize non-negative scoring weights; use equal weights if all are zero."""
    cleaned = {}
    for column in SCORING_COLUMNS:
        try:
            weight = float(weights.get(column, 0.0))
        except (TypeError, ValueError):
            weight = 0.0
        cleaned[column] = weight if np.isfinite(weight) and weight > 0 else 0.0

    total = sum(cleaned.values())
    if total == 0:
        equal_weight = 1 / len(SCORING_COLUMNS)
        return {column: equal_weight for column in SCORING_COLUMNS}
    return {column: weight / total for column, weight in cleaned.items()}


def _normalize_metric(values: pd.Series, higher_is_better: bool) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan)
    finite = numeric.dropna()
    if finite.empty:
        return pd.Series(50.0, index=values.index)

    lower = finite.quantile(0.05)
    upper = finite.quantile(0.95)
    clipped = numeric.clip(lower=lower, upper=upper)
    minimum = clipped.min()
    maximum = clipped.max()
    if pd.isna(minimum) or pd.isna(maximum) or maximum == minimum:
        normalized = pd.Series(50.0, index=values.index)
    else:
        normalized = (clipped - minimum) / (maximum - minimum) * 100
        normalized = normalized.fillna(50.0)
    return normalized if higher_is_better else 100 - normalized


def rate_funds(
    funds: pd.DataFrame, weights: Mapping[str, float]
) -> pd.DataFrame:
    """Add normalized subscores, composite scores, and percentile star ratings."""
    rated = funds.copy()
    if rated.empty:
        for score_column in (*SCORE_COLUMNS.values(), "composite_score", "percentile_rank", "star_rating", "star_display"):
            rated[score_column] = pd.Series(dtype=float)
        return rated

    normalized_weights = normalize_weights(weights)
    for metric, score_column in SCORE_COLUMNS.items():
        if metric not in rated.columns:
            rated[metric] = np.nan
        rated[score_column] = _normalize_metric(
            rated[metric], higher_is_better=metric in HIGHER_IS_BETTER
        )

    rated["composite_score"] = sum(
        rated[SCORE_COLUMNS[metric]] * weight
        for metric, weight in normalized_weights.items()
    ).clip(0, 100)
    rated["percentile_rank"] = rated["composite_score"].rank(
        pct=True, method="average"
    )

    def star_count(percentile: float) -> int:
        if percentile >= 0.85:
            return 5
        if percentile >= 0.65:
            return 4
        if percentile >= 0.35:
            return 3
        if percentile >= 0.15:
            return 2
        return 1

    rated["star_rating"] = rated["percentile_rank"].map(star_count).astype(int)
    rated["star_display"] = rated["star_rating"].map(
        lambda count: "★" * count + "☆" * (5 - count)
    )
    return rated.sort_values(
        ["composite_score", "scheme_name"],
        ascending=[False, True],
        na_position="last",
    ).reset_index(drop=True)


def downsample_series(
    df: pd.DataFrame | pd.Series, max_points: int = 300
) -> pd.DataFrame | pd.Series:
    """Downsample multi-year daily time series for lightweight Plotly rendering.

    Resamples to evenly spaced points strictly for chart rendering,
    guaranteeing boundary points (first and last observations) are preserved while
    drastically cutting WebSocket payload size and browser main-thread parsing time.
    """
    if df is None:
        return df
    n = len(df)
    if n <= max_points:
        return df

    indices = np.unique(np.linspace(0, n - 1, min(n, max_points), dtype=int))
    if isinstance(df, pd.DataFrame):
        return df.iloc[indices].reset_index(drop=True)
    elif isinstance(df, pd.Series):
        return df.iloc[indices]
    return df
