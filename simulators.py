"""Historical SIP, post-tax redemption, and rating backtest engines."""

from __future__ import annotations

import calendar
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import brentq, newton
from scipy.stats import spearmanr

from quant_engine import calculate_fund_metrics, rate_funds


LEDGER_COLUMNS = [
    "target_date",
    "purchase_date",
    "installment_idx",
    "invested_amount",
    "purchase_nav",
    "units_allotted",
]
TRAJECTORY_COLUMNS = ["date", "total_invested", "market_value", "units_held"]


def _clean_nav_frame(nav_df: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(nav_df, pd.DataFrame) or not {"date", "nav"}.issubset(nav_df):
        raise ValueError("nav_df must be a DataFrame with date and nav columns.")
    clean = nav_df[["date", "nav"]].copy()
    clean["date"] = pd.to_datetime(clean["date"], errors="coerce")
    clean["nav"] = pd.to_numeric(clean["nav"], errors="coerce")
    clean = clean.replace([np.inf, -np.inf], np.nan).dropna(subset=["date", "nav"])
    clean = clean.loc[clean["nav"] > 0]
    return clean.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)


def calculate_xirr(
    cashflows: pd.DataFrame,
    date_col: str = "date",
    amount_col: str = "amount",
) -> float:
    """Solve an irregular-date annualized return using a 365-day year basis."""
    if not isinstance(cashflows, pd.DataFrame) or not {date_col, amount_col}.issubset(cashflows):
        return float("nan")

    flows = cashflows[[date_col, amount_col]].copy()
    flows[date_col] = pd.to_datetime(flows[date_col], errors="coerce")
    flows[amount_col] = pd.to_numeric(flows[amount_col], errors="coerce")
    flows = flows.replace([np.inf, -np.inf], np.nan).dropna()
    flows = flows.groupby(date_col, as_index=False)[amount_col].sum().sort_values(date_col)
    if flows.empty or not (flows[amount_col] < 0).any() or not (flows[amount_col] > 0).any():
        return float("nan")

    start = flows[date_col].iloc[0]
    periods = (flows[date_col] - start).dt.days.to_numpy(dtype=float) / 365.0
    amounts = flows[amount_col].to_numpy(dtype=float)

    def npv(rate: float) -> float:
        if rate <= -1:
            return float("inf")
        return float(np.sum(amounts / np.power(1 + rate, periods)))

    lower = -0.999999
    lower_value = npv(lower)
    upper = 1.0
    for _ in range(12):
        upper_value = npv(upper)
        if np.isfinite(lower_value) and np.isfinite(upper_value) and lower_value * upper_value <= 0:
            try:
                return float(brentq(npv, lower, upper, maxiter=500))
            except (ValueError, RuntimeError, OverflowError):
                break
        upper = upper * 2 + 1

    try:
        solved = float(newton(npv, x0=0.1, maxiter=200))
        if np.isfinite(solved) and solved > -1 and abs(npv(solved)) < 1e-5:
            return solved
    except (ValueError, RuntimeError, OverflowError, ZeroDivisionError):
        pass
    return float("nan")


def simulate_sip(
    nav_df: pd.DataFrame,
    monthly_sip: float = 10_000,
    step_up_pct: float = 10.0,
    sip_day: int = 5,
    years: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Map monthly stepped SIPs to the next available NAV date and value daily."""
    nav = _clean_nav_frame(nav_df)
    monthly_sip = float(monthly_sip)
    step_up_pct = float(step_up_pct)
    years = int(years)
    sip_day = int(sip_day)
    if monthly_sip <= 0 or step_up_pct < 0 or years <= 0 or not 1 <= sip_day <= 31:
        raise ValueError("SIP must be positive; step-up non-negative; years positive; SIP day 1–31.")

    empty_ledger = pd.DataFrame(columns=LEDGER_COLUMNS)
    empty_trajectory = pd.DataFrame(columns=TRAJECTORY_COLUMNS)
    empty_summary = {
        "total_invested": 0.0,
        "gross_corpus": 0.0,
        "absolute_gain": 0.0,
        "pre_tax_xirr": float("nan"),
        "total_units": 0.0,
        "valuation_date": pd.NaT,
        "final_nav": float("nan"),
    }
    if nav.empty:
        return empty_ledger, empty_trajectory, empty_summary

    valuation_date = nav["date"].iloc[-1]
    window_start = valuation_date - pd.DateOffset(years=years)
    first_month = window_start.to_period("M").to_timestamp()
    month_starts = pd.date_range(first_month, valuation_date, freq="MS")
    target_records = []
    for month_index, month_start in enumerate(month_starts):
        target_day = min(sip_day, calendar.monthrange(month_start.year, month_start.month)[1])
        target_date = month_start.replace(day=target_day)
        if window_start <= target_date <= valuation_date:
            target_records.append({"target_date": target_date, "installment_idx": len(target_records)})

    if not target_records:
        return empty_ledger, empty_trajectory, empty_summary

    targets = pd.DataFrame(target_records).sort_values("target_date")
    nav_for_join = nav.rename(columns={"date": "purchase_date", "nav": "purchase_nav"})
    lots = pd.merge_asof(
        targets,
        nav_for_join.sort_values("purchase_date"),
        left_on="target_date",
        right_on="purchase_date",
        direction="forward",
        allow_exact_matches=True,
    ).dropna(subset=["purchase_date", "purchase_nav"])
    lots["invested_amount"] = monthly_sip * np.power(
        1 + step_up_pct / 100, lots["installment_idx"] // 12
    )
    lots["units_allotted"] = lots["invested_amount"] / lots["purchase_nav"]
    lots = lots[LEDGER_COLUMNS].reset_index(drop=True)

    final_nav = float(nav["nav"].iloc[-1])
    total_invested = float(lots["invested_amount"].sum())
    total_units = float(lots["units_allotted"].sum())
    gross_corpus = total_units * final_nav
    daily_nav = nav.loc[nav["date"] >= lots["purchase_date"].min()].copy()
    units_by_date = lots.groupby("purchase_date")["units_allotted"].sum()
    invested_by_date = lots.groupby("purchase_date")["invested_amount"].sum()
    daily_nav["units_bought"] = daily_nav["date"].map(units_by_date).fillna(0.0)
    daily_nav["invested_today"] = daily_nav["date"].map(invested_by_date).fillna(0.0)
    daily_nav["units_held"] = daily_nav["units_bought"].cumsum()
    daily_nav["total_invested"] = daily_nav["invested_today"].cumsum()
    daily_nav["market_value"] = daily_nav["units_held"] * daily_nav["nav"]
    trajectory = daily_nav[TRAJECTORY_COLUMNS].reset_index(drop=True)

    cashflows = pd.DataFrame(
        {
            "date": pd.concat(
                [lots["purchase_date"], pd.Series([valuation_date])], ignore_index=True
            ),
            "amount": pd.concat(
                [
                    -lots["invested_amount"],
                    pd.Series([gross_corpus]),
                ],
                ignore_index=True,
            ),
        }
    )
    summary = {
        "total_invested": total_invested,
        "gross_corpus": gross_corpus,
        "absolute_gain": gross_corpus - total_invested,
        "pre_tax_xirr": calculate_xirr(cashflows),
        "total_units": total_units,
        "valuation_date": valuation_date,
        "final_nav": final_nav,
    }
    return lots, trajectory, summary


def calculate_post_tax_takehome(
    lots: pd.DataFrame,
    valuation_date: Any,
    final_nav: float,
    expense_ratio: float = 0.0,
    exit_load_pct: float = 1.0,
    exit_load_days: int = 365,
    gross_corpus: float | None = None,
    portfolio_trajectory: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Apply FIFO lot-level exit loads and FY 2026–27 equity tax assumptions."""
    required = {"purchase_date", "invested_amount", "units_allotted"}
    if not isinstance(lots, pd.DataFrame) or not required.issubset(lots.columns):
        raise ValueError("lots must contain purchase_date, invested_amount, and units_allotted.")
    if final_nav < 0 or expense_ratio < 0 or exit_load_pct < 0 or exit_load_days < 0:
        raise ValueError("NAV and percentages/days must be non-negative.")

    valuation = pd.Timestamp(valuation_date)
    ledger = lots.copy()
    ledger["purchase_date"] = pd.to_datetime(ledger["purchase_date"], errors="coerce")
    for column in ("invested_amount", "units_allotted"):
        ledger[column] = pd.to_numeric(ledger[column], errors="coerce")
    ledger = ledger.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["purchase_date", "invested_amount", "units_allotted"]
    )
    ledger = ledger.sort_values("purchase_date").reset_index(drop=True)
    if (ledger["invested_amount"] < 0).any() or (ledger["units_allotted"] < 0).any():
        raise ValueError("Investment amounts and units must be non-negative.")

    ledger["holding_days"] = (valuation - ledger["purchase_date"]).dt.days
    ledger = ledger.loc[ledger["holding_days"] >= 0].copy()
    ledger["gross_lot_value"] = ledger["units_allotted"] * float(final_nav)
    within_exit_load_period = ledger["holding_days"] <= int(exit_load_days)
    short_term_tax = ledger["holding_days"] <= 365
    ledger["exit_load"] = np.where(
        within_exit_load_period,
        ledger["gross_lot_value"] * float(exit_load_pct) / 100,
        0.0,
    )
    ledger["net_redemption_value"] = ledger["gross_lot_value"] - ledger["exit_load"]
    ledger["capital_gain"] = ledger["net_redemption_value"] - ledger["invested_amount"]
    ledger["gain_type"] = np.where(short_term_tax, "STCG", "LTCG")
    ledger["stcg_gain"] = np.where(short_term_tax, ledger["capital_gain"], 0.0)
    ledger["ltcg_gain"] = np.where(short_term_tax, 0.0, ledger["capital_gain"])

    total_stcg = float(ledger["stcg_gain"].sum())
    total_ltcg = float(ledger["ltcg_gain"].sum())
    stcg_tax = max(0.0, total_stcg) * 0.20
    taxable_ltcg = max(0.0, total_ltcg - 125_000.0)
    ltcg_tax = taxable_ltcg * 0.125
    cess = (stcg_tax + ltcg_tax) * 0.04
    total_tax = stcg_tax + ltcg_tax + cess
    total_exit_load = float(ledger["exit_load"].sum())
    calculated_gross = float(ledger["gross_lot_value"].sum())
    gross_corpus = calculated_gross if gross_corpus is None else float(gross_corpus)
    net_take_home = max(0.0, gross_corpus - total_exit_load - total_tax)
    total_invested = float(ledger["invested_amount"].sum())

    if portfolio_trajectory is not None and not portfolio_trajectory.empty:
        trajectory = portfolio_trajectory.copy()
        if "market_value" in trajectory:
            average_aum = float(pd.to_numeric(trajectory["market_value"], errors="coerce").dropna().mean())
        else:
            average_aum = (total_invested + gross_corpus) / 2
    else:
        average_aum = (total_invested + gross_corpus) / 2
    first_purchase = ledger["purchase_date"].min() if not ledger.empty else valuation
    holding_years = max(0.0, (valuation - first_purchase).days / 365.0)
    ter_drag = max(0.0, average_aum * (float(expense_ratio) / 100) * holding_years)

    post_tax_cashflows = pd.DataFrame(
        {
            "date": pd.concat(
                [ledger["purchase_date"], pd.Series([valuation])], ignore_index=True
            ),
            "amount": pd.concat(
                [-ledger["invested_amount"], pd.Series([net_take_home])], ignore_index=True
            ),
        }
    )
    ledger["exit_load_pct"] = float(exit_load_pct)
    ledger["tax_due"] = 0.0
    ledger["estimated_lot_tax"] = 0.0
    stcg_positive = max(0.0, total_stcg)
    ltcg_positive = taxable_ltcg
    if stcg_positive > 0:
        ledger.loc[ledger["stcg_gain"] > 0, "estimated_lot_tax"] += (
            ledger.loc[ledger["stcg_gain"] > 0, "stcg_gain"] / stcg_positive * stcg_tax
        )
    if ltcg_positive > 0:
        eligible_ltcg = ledger["ltcg_gain"] > 0
        ledger.loc[eligible_ltcg, "estimated_lot_tax"] += (
            ledger.loc[eligible_ltcg, "ltcg_gain"] / float(ledger.loc[eligible_ltcg, "ltcg_gain"].sum()) * ltcg_tax
        )
    if stcg_tax + ltcg_tax > 0:
        ledger["estimated_lot_tax"] *= (stcg_tax + ltcg_tax + cess) / (stcg_tax + ltcg_tax)
    ledger["tax_due"] = ledger["estimated_lot_tax"]

    return {
        "ledger": ledger,
        "total_invested": total_invested,
        "gross_corpus": gross_corpus,
        "total_stcg": total_stcg,
        "total_ltcg": total_ltcg,
        "stcg_tax": stcg_tax,
        "taxable_ltcg": taxable_ltcg,
        "ltcg_tax": ltcg_tax,
        "cess": cess,
        "total_tax_payable": total_tax,
        "total_exit_load": total_exit_load,
        "net_take_home_corpus": net_take_home,
        "absolute_gain": net_take_home - total_invested,
        "average_aum": average_aum,
        "holding_years": holding_years,
        "estimated_ter_drag": ter_drag,
        "post_tax_xirr": calculate_xirr(post_tax_cashflows),
        "valuation_date": valuation,
        "final_nav": float(final_nav),
    }


def run_star_trap_backtest(
    histories: Mapping[int, pd.DataFrame],
    peer_pool: Sequence[Mapping[str, Any]],
    weights: Mapping[str, float],
    rf_rate: float = 0.068,
) -> dict[str, Any]:
    """Measure whether peer-relative ratings from three years ago predicted returns."""
    empty_results = pd.DataFrame(
        columns=[
            "scheme_code", "scheme_name", "past_stars", "current_stars", "rating_shift",
            "past_composite_score", "forward_3y_cagr", "forward_sharpe", "forward_max_drawdown",
            "in_sample_cagr", "status",
        ]
    )
    available = []
    excluded = []
    pool_by_code = {int(fund["scheme_code"]): fund for fund in peer_pool}
    normalized_histories: dict[int, pd.DataFrame] = {}
    for code, frame in histories.items():
        try:
            scheme_code = int(code)
            clean = _clean_nav_frame(frame)
        except (TypeError, ValueError):
            continue
        if not clean.empty:
            normalized_histories[scheme_code] = clean
            available.append(clean["date"].max())
    if not available:
        return {
            "results": empty_results,
            "summary": {"spearman_rho": float("nan"), "five_star_hit_rate": float("nan"), "star_trap_count": 0, "median_forward_cagr": float("nan")},
            "excluded": [str(fund.get("scheme_name", fund.get("scheme_code", "Unknown"))) for fund in peer_pool],
            "split_date": pd.NaT,
        }

    latest_date = max(available)
    split_date = latest_date - pd.DateOffset(years=3)
    insample_rows = []
    outsample_data: dict[int, tuple[pd.DataFrame, float]] = {}
    current_rows = []

    for scheme_code, fund in pool_by_code.items():
        history = normalized_histories.get(scheme_code)
        if history is None:
            excluded.append(str(fund.get("scheme_name", scheme_code)))
            continue
        in_sample = history.loc[history["date"] <= split_date].copy()
        forward = history.loc[history["date"] > split_date].copy()
        if in_sample.empty or forward.empty or in_sample["date"].min() > split_date - pd.DateOffset(years=3):
            excluded.append(str(fund.get("scheme_name", scheme_code)))
            continue
        past_metrics = calculate_fund_metrics(in_sample["nav"], rf_rate=rf_rate)
        current_metrics = calculate_fund_metrics(history["nav"], rf_rate=rf_rate)
        annualized = current_metrics.get("annualized_return", np.nan)
        current_metrics.update(
            {
                "scheme_code": scheme_code,
                "scheme_name": str(fund.get("scheme_name", f"Scheme {scheme_code}")),
                "expense_ratio": float(fund.get("expense_ratio", 0.0)),
            }
        )
        current_rows.append(current_metrics)
        in_sample_growth = float(in_sample["nav"].iloc[-1] / in_sample["nav"].iloc[0])
        in_sample_years = (in_sample["date"].iloc[-1] - in_sample["date"].iloc[0]).days / 365.0
        in_sample_cagr = in_sample_growth ** (1 / in_sample_years) - 1 if in_sample_years > 0 else np.nan
        forward_growth = float(forward["nav"].iloc[-1] / in_sample["nav"].iloc[-1])
        forward_years = (forward["date"].iloc[-1] - in_sample["date"].iloc[-1]).days / 365.0
        forward_cagr = forward_growth ** (1 / forward_years) - 1 if forward_years > 0 else np.nan
        forward_metrics = calculate_fund_metrics(forward["nav"], rf_rate=rf_rate)
        forward_drawdown = float(
            ((forward["nav"] - forward["nav"].cummax()) / forward["nav"].cummax()).min() * -100
        )
        insample_rows.append(
            {
                "scheme_code": scheme_code,
                "scheme_name": str(fund.get("scheme_name", f"Scheme {scheme_code}")),
                "expense_ratio": float(fund.get("expense_ratio", 0.0)),
                **past_metrics,
                "in_sample_cagr": in_sample_cagr * 100,
            }
        )
        outsample_data[scheme_code] = (
            forward,
            float(forward_cagr * 100),
        )
        outsample_data[scheme_code] += (forward_drawdown, float(forward_metrics.get("sharpe", np.nan)))

    if not insample_rows:
        return {
            "results": empty_results,
            "summary": {"spearman_rho": float("nan"), "five_star_hit_rate": float("nan"), "star_trap_count": 0, "median_forward_cagr": float("nan")},
            "excluded": excluded,
            "split_date": split_date,
        }

    past_ratings = rate_funds(pd.DataFrame(insample_rows), weights)
    current_ratings = rate_funds(pd.DataFrame(current_rows), weights)
    current_star_map = current_ratings.set_index("scheme_code")["star_rating"].to_dict()
    forward_values = [data[1] for data in outsample_data.values()]
    median_forward_cagr = float(np.nanmedian(forward_values)) if forward_values else float("nan")
    results = past_ratings[
        ["scheme_code", "scheme_name", "star_rating", "composite_score", "in_sample_cagr"]
    ].rename(
        columns={
            "star_rating": "past_stars",
            "composite_score": "past_composite_score",
        }
    )
    forward_records = []
    for scheme_code, values in outsample_data.items():
        _, forward_cagr, forward_drawdown, forward_sharpe = values
        forward_records.append(
            {
                "scheme_code": scheme_code,
                "forward_3y_cagr": forward_cagr,
                "forward_max_drawdown": forward_drawdown,
                "forward_sharpe": forward_sharpe,
            }
        )
    results = results.merge(pd.DataFrame(forward_records), on="scheme_code", how="inner")
    results["current_stars"] = results["scheme_code"].map(current_star_map).fillna(0).astype(int)
    results["rating_shift"] = results["current_stars"] - results["past_stars"]

    def status_for(row: pd.Series) -> str:
        is_trap = (row["past_stars"] >= 4 and row["forward_3y_cagr"] < median_forward_cagr) or row["rating_shift"] <= -2
        if is_trap:
            return "⚠️ Star Trap"
        if row["past_stars"] >= 4 and row["current_stars"] >= 4:
            return "✅ Consistent Compounder"
        if row["rating_shift"] >= 2 or (row["past_stars"] <= 3 and row["current_stars"] >= 4):
            return "🚀 Rising Star"
        return "➖ Neutral"

    results["status"] = results.apply(status_for, axis=1)
    rho = float("nan")
    valid_ranks = results[["past_composite_score", "forward_3y_cagr"]].dropna()
    if len(valid_ranks) >= 2:
        correlation = spearmanr(valid_ranks["past_composite_score"], valid_ranks["forward_3y_cagr"])
        rho = float(correlation.statistic)
    five_star = results.loc[results["past_stars"] == 5]
    five_star_hit_rate = (
        float((five_star["forward_3y_cagr"] > median_forward_cagr).mean() * 100)
        if not five_star.empty
        else float("nan")
    )
    return {
        "results": results.sort_values("past_composite_score", ascending=False).reset_index(drop=True),
        "summary": {
            "spearman_rho": rho,
            "five_star_hit_rate": five_star_hit_rate,
            "star_trap_count": int((results["status"] == "⚠️ Star Trap").sum()),
            "median_forward_cagr": median_forward_cagr,
        },
        "excluded": excluded,
        "split_date": split_date,
    }