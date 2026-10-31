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