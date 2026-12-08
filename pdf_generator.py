"""One-page institutional mutual-fund tear-sheet PDF generation."""

from __future__ import annotations

import io
import math
import calendar
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from fpdf import FPDF
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from scipy.optimize import brentq, newton

from quant_engine import SCORE_COLUMNS, normalize_weights


OBSIDIAN = (9, 11, 15)
CHARCOAL = (17, 20, 27)
GOLD = (212, 168, 83)
GOLD_LIGHT = (230, 195, 120)
DARK_GOLD = (166, 124, 46)
EMERALD = (16, 185, 129)
SLATE = (71, 85, 105)
LIGHT_SLATE = (249, 250, 251)
BORDER = (226, 232, 240)
MUTED = (100, 116, 139)
ROSE = (225, 29, 72)
AMBER = (212, 168, 83)
NAVY = OBSIDIAN
FACTOR_SCORES = [
    ("Rolling Return", "rolling_return", "score_return"),
    ("Sharpe Ratio", "sharpe", "score_sharpe"),
    ("Sortino Ratio", "sortino", "score_sortino"),
    ("Drawdown Protection", "max_drawdown", "score_drawdown_protection"),
    ("Cost Efficiency (Low TER)", "expense_ratio", "score_low_cost"),
]


def clean_text(text: Any) -> str:
    """Convert text to core-font-safe Latin-1 without raising encoding errors."""
    value = str(text if text is not None else "")
    value = value.replace("₹", "INR ").replace("★", "*").replace("—", "-")
    value = value.replace("–", "-").replace("·", "|").replace("“", '"').replace("”", '"')
    return value.encode("latin-1", "replace").decode("latin-1")


def _value(row: Any, key: str, default: Any = np.nan) -> Any:
    try:
        value = row.get(key, default)
    except AttributeError:
        try:
            value = row[key]
        except (KeyError, TypeError, IndexError):
            value = default
    if value is None or (isinstance(value, (float, np.floating)) and not np.isfinite(value)):
        return default
    return value


def _number(value: Any, decimals: int = 2, suffix: str = "") -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "N/A"
    if not np.isfinite(number):
        return "N/A"
    return f"{number:,.{decimals}f}{suffix}"


def _normalized_subscores(row: Any) -> list[float]:
    values = []
    for _, _, score_key in FACTOR_SCORES:
        try:
            score = float(_value(row, score_key, 50.0))
        except (TypeError, ValueError):
            score = 50.0
        values.append(float(np.clip(score, 0.0, 100.0)) if np.isfinite(score) else 50.0)
    return values


def _peer_median_row(peer_df: pd.DataFrame) -> pd.Series:
    if peer_df is None or peer_df.empty:
        return pd.Series({score_key: 50.0 for _, _, score_key in FACTOR_SCORES})
    medians = {}
    for _, metric_key, score_key in FACTOR_SCORES:
        source = score_key if score_key in peer_df else metric_key
        series = pd.to_numeric(peer_df.get(source, pd.Series(dtype=float)), errors="coerce")
        median = series.median()
        medians[score_key] = 50.0 if pd.isna(median) else float(median)
    return pd.Series(medians)


def render_radar_chart_png(
    fund_row: pd.Series, peer_median_row: pd.Series
) -> io.BytesIO:
    """Render normalized factor scores as a high-resolution polar chart."""
    labels = ["Return", "Sharpe", "Sortino", "Drawdown", "Low TER"]
    keys = [score_key for _, _, score_key in FACTOR_SCORES]

    def values(row: pd.Series) -> list[float]:
        result = []
        for key in keys:
            try:
                number = float(row.get(key, 50.0))
            except (TypeError, ValueError, AttributeError):
                number = 50.0
            result.append(float(np.clip(number, 0, 100)) if np.isfinite(number) else 50.0)
        return result

    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    angles += angles[:1]
    fund_values = values(fund_row)
    peer_values = values(peer_median_row)
    fund_values += fund_values[:1]
    peer_values += peer_values[:1]

    figure = Figure(figsize=(3.2, 2.45), facecolor="#FFFFFF", constrained_layout=True)
    FigureCanvasAgg(figure)
    axis = figure.add_subplot(111, polar=True)
    axis.set_facecolor("#FFFFFF")
    axis.plot(angles, fund_values, color="#A67C2E", linewidth=2.2, label="Selected fund")
    axis.fill(angles, fund_values, color="#D4A853", alpha=0.25)
    axis.plot(angles, peer_values, color="#64748B", linestyle="--", linewidth=1.5, label="Peer median")
    axis.fill(angles, peer_values, color="#64748B", alpha=0.08)
    axis.set_xticks(angles[:-1])
    axis.set_xticklabels(labels, fontsize=6.8, color="#11141B")
    axis.tick_params(axis="x", pad=7)
    axis.set_ylim(0, 100)
    axis.set_yticks([20, 40, 60, 80, 100])
    axis.set_yticklabels(["20", "40", "60", "80", "100"], fontsize=6, color="#64748B")
    axis.grid(color="#E2E8F0", linewidth=0.55)
    axis.spines["polar"].set_color("#CBD5E1")
    axis.legend(loc="lower center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False, fontsize=6)
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=300, bbox_inches="tight", facecolor=figure.get_facecolor())
    buffer.seek(0)
    figure.clear()
    return buffer


def render_nav_and_drawdown_png(nav_df: pd.DataFrame, fund_name: str) -> io.BytesIO:
    """Render rebased NAV growth and the corresponding underwater drawdown."""
    frame = pd.DataFrame(columns=["date", "nav"])
    if isinstance(nav_df, pd.DataFrame) and {"date", "nav"}.issubset(nav_df.columns):
        frame = nav_df[["date", "nav"]].copy()
        frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
        frame["nav"] = pd.to_numeric(frame["nav"], errors="coerce")
        frame = frame.replace([np.inf, -np.inf], np.nan).dropna().sort_values("date")
        frame = frame.loc[frame["nav"] > 0]

    figure = Figure(figsize=(5.0, 2.45), facecolor="#FFFFFF", constrained_layout=True)
    FigureCanvasAgg(figure)
    grid = figure.add_gridspec(2, 1, height_ratios=[2.2, 1], hspace=0.08)
    growth_axis = figure.add_subplot(grid[0])
    drawdown_axis = figure.add_subplot(grid[1], sharex=growth_axis)
    for axis in (growth_axis, drawdown_axis):
        axis.set_facecolor("#FFFFFF")
        axis.grid(axis="y", color="#E2E8F0", linewidth=0.55)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.spines["left"].set_color("#CBD5E1")
        axis.spines["bottom"].set_color("#CBD5E1")

    if frame.empty:
        growth_axis.text(0.5, 0.5, "NAV history unavailable", ha="center", va="center", transform=growth_axis.transAxes, color="#64748B")
        drawdown_axis.text(0.5, 0.5, "Drawdown unavailable", ha="center", va="center", transform=drawdown_axis.transAxes, color="#64748B")
    else:
        growth = frame["nav"] / frame["nav"].iloc[0] * 10_000
        drawdown = (frame["nav"] / frame["nav"].cummax() - 1) * 100
        growth_axis.plot(frame["date"], growth, color="#A67C2E", linewidth=1.9)
        growth_axis.fill_between(frame["date"], growth.to_numpy(), 0, color="#D4A853", alpha=0.14)
        growth_axis.set_ylabel("INR 10K growth", fontsize=7, color="#475569")
        growth_axis.tick_params(axis="x", labelbottom=False)
        growth_axis.tick_params(axis="y", labelsize=6, colors="#64748B")
        final_value = float(growth.iloc[-1])
        growth_axis.annotate(
            f"INR {final_value:,.0f}",
            xy=(frame["date"].iloc[-1], final_value),
            xytext=(-5, 5),
            textcoords="offset points",
            ha="right",
            fontsize=7,
            color="#A67C2E",
            fontweight="bold",
        )
        drawdown_axis.plot(frame["date"], drawdown, color="#E11D48", linewidth=1.2)
        drawdown_axis.fill_between(frame["date"], drawdown.to_numpy(), 0, color="#E11D48", alpha=0.22)
        trough = int(drawdown.idxmin())
        trough_val = float(drawdown.loc[trough])
        drawdown_axis.set_ylim(min(-1.0, trough_val * 1.35), 0.5)
        drawdown_axis.scatter([frame.loc[trough, "date"]], [trough_val], color="#BE123C", s=12, zorder=3)
        drawdown_axis.annotate(
            f"Max DD {trough_val:.1f}%",
            xy=(frame.loc[trough, "date"], trough_val),
            xytext=(5, -8),
            textcoords="offset points",
            fontsize=6,
            color="#BE123C",
            fontweight="bold",
        )
        drawdown_axis.set_ylabel("Drawdown %", fontsize=7, color="#475569")
        drawdown_axis.tick_params(axis="x", labelsize=6, colors="#64748B")
        drawdown_axis.tick_params(axis="y", labelsize=6, colors="#64748B")
    figure.suptitle(clean_text(fund_name)[:70], fontsize=8, color="#090B0F", fontweight="bold")
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=300, bbox_inches="tight", facecolor=figure.get_facecolor())
    buffer.seek(0)
    figure.clear()
    return buffer


class _TearSheetPDF(FPDF):
    def draw_star_badge(self, x: float, y: float, stars: int, score: float) -> None:
        stars = int(np.clip(stars, 1, 5))
        self.set_fill_color(*CHARCOAL)
        self.set_draw_color(*GOLD)
        self.set_line_width(0.5)
        self.rect(x, y, 56, 19, style="DF", round_corners=True, corner_radius=2)
        self.set_text_color(*GOLD_LIGHT)
        self.set_font("Helvetica", "B", 8)
        self.set_xy(x + 3, y + 4)
        self.cell(50, 4, clean_text(f"VERDICT: {stars} / 5 STARS"), align="C")
        self.set_text_color(243, 244, 246)
        self.set_font("Helvetica", "B", 8)
        self.set_xy(x + 3, y + 11)
        self.cell(50, 4, clean_text(f"COMPOSITE SCORE: {score:.1f} / 100"), align="C")


def _draw_text(pdf: FPDF, x: float, y: float, width: float, height: float, text: Any, size: float = 7, color: tuple[int, int, int] = (9, 11, 15), style: str = "") -> None:
    pdf.set_xy(x, y)
    pdf.set_font("Helvetica", style, size)
    pdf.set_text_color(*color)
    pdf.multi_cell(width, height, clean_text(text), border=0, align="L", max_line_height=height)


def _draw_kpi(pdf: FPDF, x: float, y: float, width: float, title: str, value: str, detail: str) -> None:
    pdf.set_fill_color(*LIGHT_SLATE)
    pdf.set_draw_color(*BORDER)
    pdf.set_line_width(0.25)
    pdf.rect(x, y, width, 21, style="DF", round_corners=True, corner_radius=1.2)
    pdf.set_fill_color(*GOLD)
    pdf.rect(x + 0.5, y, width - 1.0, 0.7, style="F")
    _draw_text(pdf, x + 2, y + 2.8, width - 4, 3.2, title.upper(), 5.2, MUTED, "B")
    _draw_text(pdf, x + 2, y + 7.2, width - 4, 5.0, value, 10.2, OBSIDIAN, "B")
    _draw_text(pdf, x + 2, y + 14.2, width - 4, 3.1, detail, 5.3, SLATE)


def _make_default_sip(nav_df: pd.DataFrame, expense_ratio: float) -> dict[str, Any]:
    empty = {
        "total_invested": 0.0,
        "gross_corpus": 0.0,
        "pre_tax_xirr": np.nan,
        "total_exit_load": 0.0,
        "total_tax_payable": 0.0,
        "estimated_ter_drag": 0.0,
        "net_take_home_corpus": 0.0,
        "post_tax_xirr": np.nan,
    }
    if not isinstance(nav_df, pd.DataFrame) or nav_df.empty or not {"date", "nav"}.issubset(nav_df.columns):
        return empty
    dates = pd.to_datetime(nav_df["date"], errors="coerce").dropna()
    if dates.empty:
        return empty
    available_years = max(0.0, (dates.max() - dates.min()).days / 365.25)
    horizon = min(5, int(available_years))
    if horizon < 1:
        return empty
    try:
        frame = nav_df[["date", "nav"]].copy()
        frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
        frame["nav"] = pd.to_numeric(frame["nav"], errors="coerce")
        frame = frame.replace([np.inf, -np.inf], np.nan).dropna().sort_values("date")
        frame = frame.loc[frame["nav"] > 0].drop_duplicates("date", keep="last")
        valuation_date = frame["date"].iloc[-1]
        start_date = valuation_date - pd.DateOffset(years=horizon)
        month_starts = pd.date_range(start_date.to_period("M").to_timestamp(), valuation_date, freq="MS")
        targets = []
        for month in month_starts:
            target_day = min(5, calendar.monthrange(month.year, month.month)[1])
            target = month.replace(day=target_day)
            if start_date <= target <= valuation_date:
                targets.append(target)
        if not targets:
            return empty
        target_frame = pd.DataFrame({"target_date": targets})
        nav_for_join = frame.rename(columns={"date": "purchase_date", "nav": "purchase_nav"})
        lots = pd.merge_asof(
            target_frame.sort_values("target_date"),
            nav_for_join.sort_values("purchase_date"),
            left_on="target_date",
            right_on="purchase_date",
            direction="forward",
        ).dropna(subset=["purchase_date", "purchase_nav"])
        lots["invested_amount"] = 10_000.0
        lots["units_allotted"] = lots["invested_amount"] / lots["purchase_nav"]
        final_nav = float(frame["nav"].iloc[-1])
        gross_corpus = float(lots["units_allotted"].sum() * final_nav)
        total_invested = float(lots["invested_amount"].sum())
        lots["holding_days"] = (valuation_date - lots["purchase_date"]).dt.days
        lots["gross_lot_value"] = lots["units_allotted"] * final_nav
        lots["exit_load"] = np.where(
            lots["holding_days"] <= 365, lots["gross_lot_value"] * 0.01, 0.0
        )
        lots["capital_gain"] = lots["gross_lot_value"] - lots["exit_load"] - lots["invested_amount"]
        lots["is_stcg"] = lots["holding_days"] <= 365
        stcg = float(lots.loc[lots["is_stcg"], "capital_gain"].sum())
        ltcg = float(lots.loc[~lots["is_stcg"], "capital_gain"].sum())
        stcg_tax = max(0.0, stcg) * 0.20
        ltcg_tax = max(0.0, ltcg - 125_000.0) * 0.125
        cess = (stcg_tax + ltcg_tax) * 0.04
        exit_load = float(lots["exit_load"].sum())
        tax_payable = stcg_tax + ltcg_tax + cess
        net_corpus = max(0.0, gross_corpus - exit_load - tax_payable)
        average_aum = (total_invested + gross_corpus) / 2
        holding_years = max(0.0, (valuation_date - lots["purchase_date"].min()).days / 365.0)
        ter_drag = average_aum * (float(expense_ratio) / 100) * holding_years

        def xirr(terminal_value: float) -> float:
            cash_dates = pd.concat([lots["purchase_date"], pd.Series([valuation_date])], ignore_index=True)
            cash_amounts = pd.concat([-lots["invested_amount"], pd.Series([terminal_value])], ignore_index=True)
            periods = (cash_dates - cash_dates.iloc[0]).dt.days.to_numpy(dtype=float) / 365.0
            amounts = cash_amounts.to_numpy(dtype=float)

            def npv(rate: float) -> float:
                if rate <= -1:
                    return float("inf")
                return float(np.sum(amounts / np.power(1 + rate, periods)))

            if not (amounts < 0).any() or not (amounts > 0).any():
                return float("nan")
            low, high = -0.999999, 1.0
            for _ in range(12):
                low_npv, high_npv = npv(low), npv(high)
                if np.isfinite(low_npv) and np.isfinite(high_npv) and low_npv * high_npv <= 0:
                    return float(brentq(npv, low, high, maxiter=300))
                high = high * 2 + 1
            try:
                candidate = float(newton(npv, x0=0.1, maxiter=100))
                return candidate if candidate > -1 and np.isfinite(candidate) else float("nan")
            except (ValueError, RuntimeError, OverflowError, ZeroDivisionError):
                return float("nan")

        return {
            "total_invested": total_invested,
            "gross_corpus": gross_corpus,
            "pre_tax_xirr": xirr(gross_corpus),
            "total_exit_load": exit_load,
            "total_tax_payable": tax_payable,
            "estimated_ter_drag": ter_drag,
            "net_take_home_corpus": net_corpus,
            "post_tax_xirr": xirr(net_corpus),
            "horizon_years": horizon,
        }
    except (ValueError, KeyError, TypeError, IndexError, ZeroDivisionError):
        return empty


def _sip_field(sip_summary: dict[str, Any], *keys: str, default: Any = 0.0) -> Any:
    for key in keys:
        if key in sip_summary and sip_summary[key] is not None:
            return sip_summary[key]
    return default


def generate_fund_tearsheet_pdf(
    fund_row: pd.Series,
    peer_df: pd.DataFrame,
    nav_df: pd.DataFrame,
    weights: dict[str, float],
    sip_summary: dict[str, Any] | None = None,
) -> bytes:
    """Generate and return a strictly one-page A4 portrait fund factsheet."""
    pdf = _TearSheetPDF(orientation="P", unit="mm", format="A4")
    pdf.set_margins(10, 0, 10)
    pdf.set_auto_page_break(auto=False)
    pdf.add_page()

    scheme_name = clean_text(_value(fund_row, "scheme_name", "Mutual Fund"))
    scheme_code = clean_text(_value(fund_row, "scheme_code", "N/A"))
    score = float(_value(fund_row, "composite_score", 0.0))
    stars = int(_value(fund_row, "star_rating", 1))
    rank = 1
    peer_count = 1 if peer_df is None else max(1, len(peer_df))
    if peer_df is not None and not peer_df.empty and "composite_score" in peer_df:
        ranked = peer_df.sort_values("composite_score", ascending=False).reset_index(drop=True)
        matching = pd.Series(False, index=ranked.index)
        if "scheme_code" in ranked and "scheme_code" in getattr(fund_row, "index", []):
            matching = ranked["scheme_code"].astype(str) == str(fund_row["scheme_code"])
        elif "scheme_name" in ranked:
            matching = ranked["scheme_name"].astype(str) == str(fund_row.get("scheme_name", ""))
        rank = int(np.flatnonzero(matching.to_numpy())[0] + 1) if matching.any() else 1

    # Zone 1: full-width Obsidian & Gold institutional masthead.
    pdf.set_fill_color(*OBSIDIAN)
    pdf.rect(0, 0, 210, 34, style="F")
    pdf.set_fill_color(*GOLD)
    pdf.rect(0, 33.2, 210, 0.8, style="F")
    pdf.set_text_color(*GOLD)
    pdf.set_font("Helvetica", "B", 8)
    pdf.set_xy(10, 5)
    pdf.cell(110, 4, "FOLIOVERDICT // INSTITUTIONAL MUTUAL FUND VERDICT")
    pdf.set_text_color(156, 163, 175)
    pdf.set_font("Helvetica", "", 6)
    pdf.set_xy(10, 11)
    pdf.cell(110, 3.5, clean_text(f"Generated {datetime.now():%d %b %Y %H:%M} | SEBI category: {_value(fund_row, 'scheme_category', 'Not provided')}"))
    pdf.set_text_color(243, 244, 246)
    pdf.set_font("Helvetica", "B", 14)
    pdf.set_xy(10, 18)
    title = scheme_name if len(scheme_name) <= 65 else scheme_name[:62].rstrip() + "..."
    pdf.cell(132, 7, title)
    pdf.set_text_color(203, 213, 225)
    pdf.set_font("Helvetica", "", 7)
    pdf.set_xy(10, 27)
    pdf.cell(120, 4, clean_text(f"Scheme Code: {scheme_code}"))
    pdf.draw_star_badge(143, 7, stars, score)
    pdf.set_text_color(*GOLD_LIGHT)
    pdf.set_font("Helvetica", "B", 6.5)
    pdf.set_xy(143, 28)
    pdf.cell(56, 3, clean_text(f"PEER RANK: #{rank} OF {peer_count}"), align="C")

    # Zone 2: five compact KPI cards.
    metric_keys = ["rolling_return", "sharpe", "sortino", "max_drawdown", "expense_ratio"]
    median_values: dict[str, float] = {}
    for key in metric_keys:
        if peer_df is not None and key in peer_df:
            median_values[key] = float(pd.to_numeric(peer_df[key], errors="coerce").median())
        else:
            median_values[key] = np.nan
    rolling = float(_value(fund_row, "rolling_return"))
    rolling_median = median_values["rolling_return"]
    delta = rolling - rolling_median if np.isfinite(rolling) and np.isfinite(rolling_median) else np.nan
    risk_free = float(_value(fund_row, "risk_free_rate", 0.068))
    if risk_free > 1:
        risk_free /= 100
    kpis = [
        ("3Y Rolling Return", f"{_number(rolling, 2, '%')}", f"vs peer median {_number(delta, 2, ' pp')}",),
        ("Sharpe Ratio", _number(_value(fund_row, "sharpe"), 2), f"Risk-free {_number(risk_free * 100, 1, '%')}"),
        ("Sortino Ratio", _number(_value(fund_row, "sortino"), 2), "Downside efficiency"),
        ("Max Drawdown", f"-{_number(_value(fund_row, 'max_drawdown'), 2, '%')}", "Peak-to-trough"),
        ("Expense Ratio (TER)", f"{_number(_value(fund_row, 'expense_ratio'), 2, '%')}", "Annual direct-plan cost"),
    ]
    card_width = 36.2
    for index, (label, value, detail) in enumerate(kpis):
        _draw_kpi(pdf, 10 + index * 38.45, 38, card_width, label, value, detail)

    # Zone 3: radar and NAV/drawdown chart pair.
    pdf.set_text_color(*NAVY)
    pdf.set_font("Helvetica", "B", 7)
    pdf.set_xy(10, 63)
    pdf.cell(85, 4, "MULTI-FACTOR RADAR PROFILE (VS. PEER MEDIAN)")
    pdf.set_xy(100, 63)
    pdf.cell(100, 4, "HISTORICAL WEALTH GROWTH (INR 10K) & DRAWDOWN HORIZON")
    peer_median = _peer_median_row(peer_df)
    radar_buffer = render_radar_chart_png(fund_row, peer_median)
    nav_buffer = render_nav_and_drawdown_png(nav_df, scheme_name)
    pdf.image(radar_buffer, x=10, y=68, w=85, h=78)
    pdf.image(nav_buffer, x=100, y=68, w=100, h=78)

    # Zone 4: factor decomposition with vector score bars.
    pdf.set_text_color(*OBSIDIAN)
    pdf.set_font("Helvetica", "B", 8)
    pdf.set_xy(10, 151)
    pdf.cell(190, 5, "FACTOR DECOMPOSITION & RISK BREAKDOWN")
    column_x = [10, 54, 77, 100, 139, 162]
    column_widths = [44, 23, 23, 39, 23, 38]
    headers = ["Quantitative Factor", "Raw Metric", "Category Median", "Percentile Score", "User Weight", "Weighted Contribution"]
    header_y = 157
    pdf.set_fill_color(*CHARCOAL)
    pdf.rect(10, header_y, 190, 8, style="F")
    for x, width, label in zip(column_x, column_widths, headers):
        _draw_text(pdf, x + 1, header_y + 2, width - 2, 3.5, label, 5.1, GOLD_LIGHT, "B")

    normalized_weights = normalize_weights(weights)
    row_y = header_y + 8
    row_height = 6.6
    factor_values = []
    for index, (label, metric_key, score_key) in enumerate(FACTOR_SCORES):
        raw = _value(fund_row, metric_key)
        median = median_values.get(metric_key, np.nan)
        subscore = _normalized_subscores(fund_row)[index]
        weight_key = metric_key if metric_key in normalized_weights else "expense_ratio"
        weight = normalized_weights.get(weight_key, 0.0)
        contribution = subscore * weight
        factor_values.append((label, subscore, contribution))
        y = row_y + index * row_height
        if index % 2 == 0:
            pdf.set_fill_color(*LIGHT_SLATE)
            pdf.rect(10, y, 190, row_height, style="F")
        _draw_text(pdf, column_x[0] + 1, y + 1.8, column_widths[0] - 2, 3, label, 5.5, OBSIDIAN)
        raw_text = _number(raw, 2, "%" if metric_key in {"rolling_return", "max_drawdown", "expense_ratio"} else "")
        median_text = _number(median, 2, "%" if metric_key in {"rolling_return", "max_drawdown", "expense_ratio"} else "")
        _draw_text(pdf, column_x[1] + 1, y + 1.8, column_widths[1] - 2, 3, raw_text, 5.2, SLATE)
        _draw_text(pdf, column_x[2] + 1, y + 1.8, column_widths[2] - 2, 3, median_text, 5.2, SLATE)
        bar_color = EMERALD if subscore >= 70 else GOLD if subscore >= 40 else ROSE
        bar_x = column_x[3] + 1
        bar_y = y + 3.8
        pdf.set_fill_color(226, 232, 240)
        pdf.rect(bar_x, bar_y, 23, 1.7, style="F")
        pdf.set_fill_color(*bar_color)
        pdf.rect(bar_x, bar_y, max(0.4, 23 * subscore / 100), 1.7, style="F")
        _draw_text(pdf, bar_x + 24, y + 1.8, 13, 3, f"{subscore:.0f}", 5.2, OBSIDIAN, "B")
        _draw_text(pdf, column_x[4] + 1, y + 1.8, column_widths[4] - 2, 3, f"{weight * 100:.1f}%", 5.2, SLATE)
        _draw_text(pdf, column_x[5] + 1, y + 1.8, column_widths[5] - 2, 3, f"{contribution:.1f} pts", 5.2, OBSIDIAN, "B")

    commentary_y = row_y + len(FACTOR_SCORES) * row_height + 2
    pdf.set_fill_color(*LIGHT_SLATE)
    pdf.set_draw_color(*BORDER)
    pdf.rect(10, commentary_y, 190, 21, style="DF", round_corners=True, corner_radius=1.5)
    pdf.set_fill_color(*GOLD)
    pdf.rect(10, commentary_y + 1, 1.1, 19, style="F")
    strongest = max(factor_values, key=lambda item: item[2])
    drawdown = float(_value(fund_row, "max_drawdown"))
    peer_drawdown = median_values.get("max_drawdown", np.nan)
    if np.isfinite(drawdown) and np.isfinite(peer_drawdown):
        downside_text = "lower" if drawdown <= peer_drawdown else "higher"
        downside_note = f"Maximum drawdown is {downside_text} than the peer median ({drawdown:.2f}% vs {peer_drawdown:.2f}%)."
    else:
        downside_note = "Peer-relative drawdown comparison is unavailable for this fund."
    dominant_weight = max(normalized_weights, key=normalized_weights.get)
    bullets = [
        f"Strongest weighted factor: {strongest[0]} contributes {strongest[2]:.1f} of the composite points.",
        downside_note,
        f"Current weight profile emphasizes {dominant_weight.replace('_', ' ')} at {normalized_weights[dominant_weight] * 100:.1f}%; verdict is {stars}/5 stars.",
    ]
    for index, bullet in enumerate(bullets):
        _draw_text(pdf, 13.5, commentary_y + 2 + index * 5.8, 183, 4, f"- {bullet}", 5.8, OBSIDIAN)

    # Zone 5: investor take-home summary and compliance footer.
    pdf.set_text_color(*OBSIDIAN)
    pdf.set_font("Helvetica", "B", 8)
    pdf.set_xy(10, 232)
    pdf.cell(190, 5, "REAL-WORLD INVESTOR TAKE-HOME SNAPSHOT")
    sip = sip_summary if sip_summary is not None else _make_default_sip(nav_df, float(_value(fund_row, "expense_ratio", 0.0)))
    total_invested = float(_sip_field(sip, "total_invested", default=0.0))
    gross_corpus = float(_sip_field(sip, "gross_corpus", "pre_tax_corpus", default=0.0))
    pre_xirr = _sip_field(sip, "pre_tax_xirr", default=np.nan)
    friction = float(_sip_field(sip, "total_exit_load", default=0.0)) + float(_sip_field(sip, "total_tax_payable", default=0.0))
    net_corpus = float(_sip_field(sip, "net_take_home_corpus", "net_redemption_value", default=gross_corpus))
    post_xirr = _sip_field(sip, "post_tax_xirr", default=np.nan)
    horizon = _sip_field(sip, "horizon_years", default=5)
    strip = [
        ("TOTAL INVESTED", f"INR {total_invested:,.0f}", f"INR 10,000/month | {horizon}Y"),
        ("PRE-TAX CORPUS & XIRR", f"INR {gross_corpus:,.0f}", f"XIRR {_number(float(pre_xirr) * 100 if np.isfinite(float(pre_xirr)) else np.nan, 2, '%')}"),
        ("EST. TAX & EXIT LOAD", f"INR {friction:,.0f}", "FIFO estimate incl. cess"),
        ("NET TAKE-HOME & XIRR", f"INR {net_corpus:,.0f}", f"Post-tax XIRR {_number(float(post_xirr) * 100 if np.isfinite(float(post_xirr)) else np.nan, 2, '%')}"),
    ]
    strip_y = 238
    strip_width = 45.75
    for index, (label, value, detail) in enumerate(strip):
        x = 10 + index * 48.08
        pdf.set_fill_color(*LIGHT_SLATE)
        pdf.set_draw_color(*(GOLD if index == 3 else BORDER))
        pdf.set_line_width(0.4 if index == 3 else 0.25)
        pdf.rect(x, strip_y, strip_width, 28, style="DF", round_corners=True, corner_radius=1.4)
        _draw_text(pdf, x + 2, strip_y + 3, strip_width - 4, 3.2, label, 5.0, MUTED, "B")
        _draw_text(pdf, x + 2, strip_y + 9, strip_width - 4, 5.2, value, 8.0, EMERALD if index == 3 else OBSIDIAN, "B")
        _draw_text(pdf, x + 2, strip_y + 19, strip_width - 4, 3.5, detail, 4.8, SLATE)

    pdf.set_draw_color(*GOLD)
    pdf.set_line_width(0.35)
    pdf.line(10, 278, 200, 278)
    _draw_text(
        pdf,
        10,
        281,
        190,
        3.2,
        "FolioVerdict Institutional Analytics | Data Source: AMFI / MFapi.in Historical NAV Feed. Ratings are dynamically computed based on user-selected factor weights. Mutual Fund investments are subject to market risks.",
        6.2,
        MUTED,
    )
    output = pdf.output()
    return bytes(output)