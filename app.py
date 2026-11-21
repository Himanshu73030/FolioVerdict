"""Streamlit dashboard for peer-relative Indian mutual fund ratings."""

from __future__ import annotations

import html
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="QuantStar Fund Ratings", page_icon="📈", layout="wide")

from data_fetcher import fetch_scheme_history, get_default_peer_group, search_schemes
from quant_engine import (
    SCORE_COLUMNS,
    calculate_capture_ratios,
    calculate_drawdown_recovery,
    calculate_fund_metrics,
    calculate_jensen_alpha_beta,
    calculate_rolling_beat_rate,
    calculate_ulcer_index,
    normalize_weights,
    rate_funds,
)
from pdf_generator import generate_fund_tearsheet_pdf
from simulators import calculate_post_tax_takehome, run_star_trap_backtest, simulate_sip
from regulatory_intelligence import (
    HISTORICAL_REGIMES,
    MONTHLY_REGIMES,
    apply_illiquidity_penalty,
    calculate_portfolio_diversification_score,
    classify_nifty_months,
    common_stocks_breakdown,
    compute_holdings_overlap,
    compute_sebi_liquidity_scores,
    default_holdings_for_peer_pool,
    default_liquidity_metadata,
    evaluate_funds_by_regime,
    fetch_nifty_benchmark,
    parse_uploaded_holdings_csv,
)
from stock_engine import (
    DEFAULT_WATCHLIST,
    analyze_stock,
    analyze_watchlist,
    format_ticker,
    score_to_rating,
)

PRESETS = {
    "Conservative": {
        "rolling_return": 15,
        "sharpe": 15,
        "sortino": 25,
        "max_drawdown": 35,
        "expense_ratio": 10,
    },
    "Balanced": {
        "rolling_return": 25,
        "sharpe": 25,
        "sortino": 20,
        "max_drawdown": 20,
        "expense_ratio": 10,
    },
    "Aggressive": {
        "rolling_return": 45,
        "sharpe": 20,
        "sortino": 20,
        "max_drawdown": 10,
        "expense_ratio": 5,
    },
}
WEIGHT_LABELS = {
    "rolling_return": "3Y Rolling Return",
    "sharpe": "Sharpe Ratio",
    "sortino": "Sortino Ratio",
    "max_drawdown": "Drawdown Protection",
    "expense_ratio": "Low Expense Ratio",
}
WEIGHT_KEYS = {key: f"weight_{key}" for key in WEIGHT_LABELS}


def _apply_profile_preset() -> None:
    profile = st.session_state.get("risk_profile")
    if profile in PRESETS:
        for metric, value in PRESETS[profile].items():
            st.session_state[WEIGHT_KEYS[metric]] = value


def _mark_profile_custom() -> None:
    st.session_state["risk_profile"] = "Custom"


def _initialize_session() -> None:
    if "peer_pool" not in st.session_state:
        st.session_state["peer_pool"] = get_default_peer_group()
    if "pool_editor_version" not in st.session_state:
        st.session_state["pool_editor_version"] = 0
    if "risk_profile" not in st.session_state:
        st.session_state["risk_profile"] = "Balanced"
    if st.session_state["risk_profile"] == "Moderate / Balanced":
        st.session_state["risk_profile"] = "Balanced"
    for metric, value in PRESETS["Balanced"].items():
        st.session_state.setdefault(WEIGHT_KEYS[metric], value)
    st.session_state.setdefault("lookback_years", 5)
    st.session_state.setdefault("risk_free_rate", 6.8)
    st.session_state.setdefault("search_results", [])
    st.session_state.setdefault("search_error", None)
    st.session_state.setdefault("search_query", "")
    st.session_state.setdefault("growth_initial_amount", 10_000)
    st.session_state.setdefault("regulatory_apply_penalty", False)
    st.session_state.setdefault("regulatory_penalty_threshold", 10.0)
    st.session_state.setdefault("regulatory_penalty_max", 15.0)
    st.session_state.setdefault("regulatory_holdings_upload", None)
    if "regulatory_liquidity_metadata" not in st.session_state:
        st.session_state["regulatory_liquidity_metadata"] = default_liquidity_metadata(
            st.session_state["peer_pool"]
        )
    if "regulatory_holdings" not in st.session_state:
        st.session_state["regulatory_holdings"] = default_holdings_for_peer_pool(
            st.session_state["peer_pool"]
        )
    if "stock_watchlist" not in st.session_state:
        st.session_state["stock_watchlist"] = list(DEFAULT_WATCHLIST)
    if "scanned_stocks" not in st.session_state:
        st.session_state["scanned_stocks"] = []
    if "selected_screener_ticker" not in st.session_state:
        st.session_state["selected_screener_ticker"] = DEFAULT_WATCHLIST[0]


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
        :root {
            --ink: #f9fafb;
            --muted: #9ca3af;
            --emerald: #10b981;
            --cyan: #22d3ee;
            --rose: #f43f5e;
            --line: rgba(255,255,255,.08);
        }
        html, body, [class*="css"], [data-testid="stMarkdownContainer"] {
            font-family: 'Plus Jakarta Sans', sans-serif;
        }
        [data-testid="stAppViewContainer"] > .main .block-container {
            padding-top: 1.5rem;
            max-width: 1540px;
        }
        [data-testid="stAppViewContainer"] {
            background: linear-gradient(180deg, #0b0f19 0%, #0c111d 55%, #0b0f19 100%);
        }
        [data-testid="stSidebar"] {
            background: #0e1420;
            border-right: 1px solid var(--line);
        }
        .hero-row { display:flex; align-items:center; justify-content:space-between; gap:20px; margin:4px 0 24px; }
        .hero-title { margin:0; color:var(--ink); font-size:clamp(1.6rem, 3vw, 2.25rem); font-weight:800; line-height:1.15; }
        .hero-title span { color:#34d399; background:linear-gradient(90deg,#34d399,#22d3ee); background-clip:text; -webkit-background-clip:text; -webkit-text-fill-color:transparent; }
        .hero-subtitle { margin:7px 0 0; color:var(--muted); font-size:.88rem; }
        .status-pill { display:inline-flex; align-items:center; gap:8px; border:1px solid rgba(16,185,129,.28); background:rgba(16,185,129,.09); border-radius:999px; padding:7px 11px; color:#a7f3d0; font-size:.72rem; font-weight:700; white-space:nowrap; }
        .status-dot { color:#34d399; text-shadow:0 0 10px rgba(52,211,153,.8); }
        .glass-card { height:100%; min-height:240px; padding:20px; border-radius:16px; border:1px solid rgba(255,255,255,.08); background:linear-gradient(145deg,rgba(30,41,59,.7),rgba(15,23,42,.85)); backdrop-filter:blur(12px); transition:transform .25s cubic-bezier(.4,0,.2,1), border-color .25s ease, box-shadow .25s ease; animation:rise-in .4s ease both; }
        .glass-card:hover { transform:translateY(-4px); border-color:rgba(52,211,153,.35); box-shadow:0 12px 34px rgba(16,185,129,.08),0 0 24px rgba(99,102,241,.08); }
        .podium-card.rank-1 { border-top:2px solid #fbbf24; }
        .podium-card.rank-2 { border-top:2px solid #cbd5e1; }
        .podium-card.rank-3 { border-top:2px solid #c08457; }
        .podium-top { display:flex; align-items:center; justify-content:space-between; gap:8px; }
        .rank-medal { color:#fbbf24; font-size:.72rem; font-weight:800; letter-spacing:.08em; }
        .rank-2 .rank-medal { color:#cbd5e1; }
        .rank-3 .rank-medal { color:#d19a6a; }
        .star-badge { display:inline-flex; border-radius:999px; padding:5px 9px; color:#422006; background:linear-gradient(110deg,#f59e0b,#fbbf24); box-shadow:0 0 15px rgba(245,158,11,.16); font-size:.78rem; font-weight:800; text-shadow:0 0 8px rgba(255,255,255,.45); white-space:nowrap; }
        .fund-title { margin:18px 0 6px; min-height:42px; color:var(--ink); font-size:1rem; font-weight:700; line-height:1.35; }
        .score-line { display:flex; align-items:baseline; gap:6px; margin:10px 0 16px; }
        .score-value { color:#f9fafb; font-size:2rem; font-weight:800; line-height:1; }
        .score-max { color:var(--muted); font-size:.8rem; }
        .card-metrics { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:8px; border-top:1px solid var(--line); padding-top:14px; }
        .mini-label { display:block; color:#9ca3af; font-size:.62rem; line-height:1.3; }
        .mini-value { display:block; margin-top:5px; font-size:.78rem; font-weight:700; white-space:nowrap; }
        .metric-pill-pos { color:#6ee7b7; }
        .metric-pill-cyan { color:#67e8f9; }
        .metric-pill-neg { color:#fda4af; }
        .rating-pill { display:inline-flex; align-items:center; border-radius:999px; padding:3px 9px; font-size:.72rem; font-weight:700; white-space:nowrap; }
        .rating-pill-strong-buy { background:rgba(16,185,129,.22); border:1px solid #10b981; color:#34d399; }
        .rating-pill-buy { background:rgba(16,185,129,.12); border:1px solid rgba(16,185,129,.4); color:#6ee7b7; }
        .rating-pill-hold { background:rgba(245,158,11,.16); border:1px solid #f59e0b; color:#fbbf24; }
        .rating-pill-sell { background:rgba(244,63,94,.16); border:1px solid rgba(244,63,94,.5); color:#fda4af; }
        .rating-pill-strong-sell { background:rgba(244,63,94,.28); border:1px solid #f43f5e; color:#ff4d6d; }
        .stock-kpi-card { padding:14px 18px; border-radius:12px; border:1px solid var(--line); background:rgba(17,24,39,.6); }
        .stock-kpi-title { font-size:.68rem; color:#9ca3af; text-transform:uppercase; font-weight:700; margin-bottom:4px; }
        .stock-kpi-val { font-size:1.6rem; font-weight:800; line-height:1; }
        .section-kicker { color:#6ee7b7; font-size:.68rem; font-weight:800; letter-spacing:.12em; text-transform:uppercase; margin:0 0 8px; }
        .section-title { color:#f9fafb; font-size:1.1rem; font-weight:700; margin:0 0 12px; }
        [data-testid="stTabs"] [role="tablist"] { gap:8px; border-bottom:0; }
        [data-testid="stTabs"] button[role="tab"] { border:1px solid transparent; border-radius:999px; padding:8px 15px; color:#9ca3af; background:rgba(255,255,255,.025); transition:all .2s ease; }
        [data-testid="stTabs"] button[role="tab"]:hover { color:#f9fafb; background:rgba(255,255,255,.07); }
        [data-testid="stTabs"] button[role="tab"][aria-selected="true"] { color:#a7f3d0; background:rgba(16,185,129,.12); border-color:rgba(16,185,129,.25); }
        [data-testid="stTabs"] [data-baseweb="tab-border"] { display:none; }
        div[data-testid="stButton"] button, div[data-testid="stDownloadButton"] button { border-radius:10px; transition:transform .18s ease, border-color .18s ease, background .18s ease; }
        div[data-testid="stButton"] button:hover, div[data-testid="stDownloadButton"] button:hover { transform:translateY(-1px); border-color:rgba(52,211,153,.45); }
        div[data-testid="stSlider"] [data-baseweb="slider"] { padding-top:2px; }
        @keyframes rise-in { from { opacity:0; transform:translateY(8px); } to { opacity:1; transform:translateY(0); } }
        @media (max-width: 760px) {
            .hero-row { align-items:flex-start; flex-direction:column; }
            .glass-card { min-height:220px; padding:16px; }
            .fund-title { min-height:58px; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def apply_modern_plotly_theme(figure: go.Figure) -> go.Figure:
    figure.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17,24,39,.4)",
        font={"family": "Plus Jakarta Sans, sans-serif", "color": "#9CA3AF", "size": 12},
        hovermode="x unified",
        hoverlabel={"bgcolor": "#1F2937", "bordercolor": "#374151", "font": {"color": "#F9FAFB"}},
        margin={"l": 20, "r": 20, "t": 52, "b": 24},
        colorway=["#10B981", "#22D3EE", "#F59E0B", "#F43F5E", "#818CF8", "#A3E635"],
        legend={"bgcolor": "rgba(0,0,0,0)", "font": {"color": "#D1D5DB"}},
    )
    axis_style = {"gridcolor": "rgba(255,255,255,.05)", "zerolinecolor": "rgba(255,255,255,.08)", "linecolor": "rgba(255,255,255,.08)"}
    figure.update_xaxes(**axis_style)
    figure.update_yaxes(**axis_style)
    for trace in figure.data:
        if "lines" in (getattr(trace, "mode", "") or ""):
            line_style = trace.line.to_plotly_json()
            line_style.update({"shape": "spline", "width": 2.5})
            trace.update(line=line_style)
    return figure


def _current_weights() -> dict[str, float]:
    return {
        metric: float(st.session_state[widget_key])
        for metric, widget_key in WEIGHT_KEYS.items()
    }


def _sanitize_peer_pool(edited: pd.DataFrame) -> list[dict[str, Any]]:
    existing = {
        int(fund["scheme_code"]): fund for fund in st.session_state["peer_pool"]
    }
    cleaned = []
    seen_codes = set()
    for record in edited.to_dict("records"):
        code = record.get("scheme_code")
        if pd.isna(code):
            continue
        try:
            scheme_code = int(float(code))
        except (TypeError, ValueError, OverflowError):
            continue
        if scheme_code in seen_codes:
            continue
        seen_codes.add(scheme_code)

        expense_ratio = pd.to_numeric(record.get("expense_ratio"), errors="coerce")
        if pd.isna(expense_ratio) or not np.isfinite(expense_ratio) or expense_ratio < 0:
            expense_ratio = existing.get(scheme_code, {}).get("expense_ratio", 0.0)
        scheme_name = str(record.get("scheme_name", "")).strip()
        if not scheme_name:
            scheme_name = existing.get(scheme_code, {}).get(
                "scheme_name", f"Scheme {scheme_code}"
            )
        cleaned.append(
            {
                "scheme_code": scheme_code,
                "scheme_name": scheme_name,
                "expense_ratio": float(expense_ratio),
            }
        )
    return cleaned


def _build_rated_pool(
    peer_pool: list[dict[str, Any]], lookback_years: int, rf_rate: float
) -> tuple[pd.DataFrame, dict[int, pd.DataFrame], list[str]]:
    fund_metrics = []
    histories = {}
    warnings = []

    for fund in peer_pool:
        result = fetch_scheme_history(fund["scheme_code"], lookback_years)
        history = result["history"]
        if result["error"]:
            warnings.append(f"{fund['scheme_name']}: {result['error']}")
            continue

        histories[int(fund["scheme_code"])] = history
        first_date = history["date"].min()
        last_date = history["date"].max()
        years_available = (last_date - first_date).days / 365.25
        if years_available < 1:
            warnings.append(
                f"{fund['scheme_name']}: only {years_available:.1f} years of NAV history; at least one year is required for ratings."
            )
            continue

        metrics = calculate_fund_metrics(history["nav"], rf_rate=rf_rate)
        metrics.update(
            {
                "scheme_code": int(fund["scheme_code"]),
                "scheme_name": str(
                    result["meta"].get("scheme_name") or fund["scheme_name"]
                ),
                "scheme_category": str(result["meta"].get("scheme_category") or "Not provided"),
                "expense_ratio": float(fund["expense_ratio"]),
                "years_available": years_available,
            }
        )
        fund_metrics.append(metrics)

    return pd.DataFrame(fund_metrics), histories, warnings


@st.fragment
def _render_pdf_tearsheet_export(
    rated: pd.DataFrame,
    histories: dict[int, pd.DataFrame],
    weights: dict[str, float],
) -> None:
    if rated.empty:
        return
    st.markdown("**Export Institutional Tear-Sheet (PDF)**")
    row_by_code = {
        int(row["scheme_code"]): row for _, row in rated.iterrows()
    }
    fund_codes = list(row_by_code)
    selected_code = st.selectbox(
        "Select Fund for Tear-Sheet Export",
        options=fund_codes,
        format_func=lambda code: str(row_by_code[code]["scheme_name"]),
        key="tearsheet_fund_code",
    )
    selected_row = row_by_code[int(selected_code)]
    nav_history = histories.get(int(selected_code), pd.DataFrame(columns=["date", "nav"]))
    try:
        pdf_bytes = generate_fund_tearsheet_pdf(
            fund_row=selected_row,
            peer_df=rated,
            nav_df=nav_history,
            weights=weights,
        )
        scheme_code = int(selected_row["scheme_code"])
        date_str = pd.Timestamp.now().strftime("%Y%m%d")
        st.download_button(
            label="⬇️ Download 1-Page PDF Tear-Sheet",
            data=pdf_bytes,
            file_name=f"QuantStar_TearSheet_{scheme_code}_{date_str}.pdf",
            mime="application/pdf",
            width="stretch",
            key="download_fund_tearsheet_pdf",
        )
    except Exception as error:
        st.error(f"Could not generate the tear-sheet: {error}")


def _render_leaderboard(
    rated: pd.DataFrame,
    histories: dict[int, pd.DataFrame],
    weights: dict[str, float],
) -> None:
    if rated.empty:
        st.info("No funds with at least one year of usable history are available to rate.")
        return

    st.markdown('<p class="section-kicker">Peer podium</p>', unsafe_allow_html=True)
    podium_columns = st.columns(3)
    rank_styles = {1: "rank-1", 2: "rank-2", 3: "rank-3"}
    medals = {1: "01 · GOLD", 2: "02 · SILVER", 3: "03 · BRONZE"}
    for rank, (_, fund) in enumerate(rated.head(3).iterrows(), start=1):
        rolling_return = fund.get("rolling_return")
        sharpe = fund.get("sharpe")
        drawdown = fund.get("max_drawdown")
        values = {
            "return": "N/A" if pd.isna(rolling_return) else f"{rolling_return:.2f}%",
            "sharpe": "N/A" if pd.isna(sharpe) else f"{sharpe:.2f}",
            "drawdown": "N/A" if pd.isna(drawdown) else f"-{drawdown:.2f}%",
        }
        card = f"""
        <div class="glass-card podium-card {rank_styles[rank]}">
          <div class="podium-top"><span class="rank-medal">{medals[rank]}</span><span class="star-badge">{html.escape(str(fund['star_display']))}</span></div>
          <div class="fund-title">{html.escape(str(fund['scheme_name']))}</div>
          <div class="score-line"><span class="score-value">{fund['composite_score']:.1f}</span><span class="score-max">/ 100</span></div>
          <div class="card-metrics">
            <div><span class="mini-label">3Y ROLLING CAGR</span><span class="mini-value metric-pill-pos">{values['return']}</span></div>
            <div><span class="mini-label">SHARPE RATIO</span><span class="mini-value metric-pill-cyan">{values['sharpe']}</span></div>
            <div><span class="mini-label">MAX DRAWDOWN</span><span class="mini-value metric-pill-neg">{values['drawdown']}</span></div>
          </div>
        </div>
        """
        with podium_columns[rank - 1]:
            st.markdown(card, unsafe_allow_html=True)

    _render_pdf_tearsheet_export(rated, histories, weights)

    st.markdown('<p class="section-kicker" style="margin-top:26px">Live peer ratings</p>', unsafe_allow_html=True)
    display = rated[
        ["scheme_name", "star_display", "composite_score", "rolling_return", "sharpe", "sortino", "max_drawdown", "expense_ratio"]
    ].rename(columns={
        "scheme_name": "Fund Name",
        "star_display": "Rating",
        "composite_score": "Composite Score",
        "rolling_return": "3Y Rolling Return",
        "sharpe": "Sharpe Ratio",
        "sortino": "Sortino Ratio",
        "max_drawdown": "Max Drawdown",
        "expense_ratio": "Expense Ratio",
    })
    display["Max Drawdown"] = -display["Max Drawdown"]
    st.dataframe(
        display,
        width="stretch",
        hide_index=True,
        column_config={
            "Composite Score": st.column_config.ProgressColumn(
                "Composite Score", min_value=0, max_value=100, format="%.1f / 100"
            ),
            "Rating": st.column_config.TextColumn("Rating", width="small"),
            "3Y Rolling Return": st.column_config.NumberColumn(format="%.2f %%"),
            "Sharpe Ratio": st.column_config.NumberColumn(format="%.2f"),
            "Sortino Ratio": st.column_config.NumberColumn(format="%.2f"),
            "Max Drawdown": st.column_config.NumberColumn(format="%.2f %%"),
            "Expense Ratio": st.column_config.NumberColumn(format="%.2f %%"),
        },
    )


def _render_search_and_pool() -> None:
    st.subheader("Search Indian mutual funds")
    with st.form("scheme_search_form"):
        query = st.text_input(
            "Fund or scheme name",
            placeholder="e.g. Nifty 50 Index Fund",
            key="search_query",
        )
        search_submitted = st.form_submit_button("Search MFAPI")

    if search_submitted:
        try:
            st.session_state["search_results"] = search_schemes(query)
            st.session_state["search_error"] = None
        except Exception as error:
            st.session_state["search_results"] = []
            st.session_state["search_error"] = str(error)

    if st.session_state["search_error"]:
        if st.button("Retry search", key="retry_scheme_search"):
            try:
                st.session_state["search_results"] = search_schemes(
                    st.session_state["search_query"]
                )
                st.session_state["search_error"] = None
            except Exception as error:
                st.session_state["search_results"] = []
                st.session_state["search_error"] = str(error)
        if st.session_state["search_error"]:
            st.warning(
                "MFAPI is temporarily unavailable or slow. Retry the search in a moment."
            )
            st.caption(st.session_state["search_error"])

    results = st.session_state["search_results"]
    if results:
        choices = {result["scheme_code"]: result for result in results}
        with st.form("add_scheme_form"):
            selected_code = st.selectbox(
                "Search results",
                options=list(choices),
                format_func=lambda code: f"{choices[code]['scheme_name']} ({code})",
            )
            expense_ratio = st.number_input(
                "Expense Ratio (%)", min_value=0.0, max_value=20.0, value=0.5, step=0.05
            )
            add_submitted = st.form_submit_button("Add to comparison pool")
        if add_submitted:
            if any(
                int(fund["scheme_code"]) == int(selected_code)
                for fund in st.session_state["peer_pool"]
            ):
                st.info("That scheme is already in the comparison pool.")
            else:
                selected = choices[selected_code]
                st.session_state["peer_pool"].append(
                    {
                        "scheme_code": int(selected_code),
                        "scheme_name": selected["scheme_name"],
                        "expense_ratio": float(expense_ratio),
                    }
                )
                st.session_state["pool_editor_version"] += 1
                st.success(f"Added {selected['scheme_name']} to the pool.")
    elif search_submitted and not st.session_state["search_error"]:
        st.info("No schemes matched that search.")

    st.subheader("Active comparison pool")
    if not st.session_state["peer_pool"]:
        st.info("The pool is empty. Search for a scheme above to add one.")
        return

    pool_frame = pd.DataFrame(st.session_state["peer_pool"])
    editor_key = f"peer_pool_editor_{st.session_state['pool_editor_version']}"
    edited_pool = st.data_editor(
        pool_frame,
        key=editor_key,
        num_rows="dynamic",
        hide_index=True,
        width="stretch",
        column_config={
            "scheme_code": st.column_config.NumberColumn(
                "Scheme Code", disabled=True, format="%d"
            ),
            "scheme_name": st.column_config.TextColumn("Fund Name", disabled=True),
            "expense_ratio": st.column_config.NumberColumn(
                "Expense Ratio (%)", min_value=0.0, max_value=20.0, step=0.01
            ),
        },
    )
    cleaned_pool = _sanitize_peer_pool(edited_pool)
    if cleaned_pool != st.session_state["peer_pool"]:
        st.session_state["peer_pool"] = cleaned_pool


def _render_efficiency_frontier(rated: pd.DataFrame) -> None:
    frontier = rated.dropna(subset=["volatility", "rolling_return"])
    if frontier.empty:
        st.info("Volatility and rolling-return history are not yet available for a frontier plot.")
        return

    marker_sizes = 12 + frontier["composite_score"].clip(0, 100) * 0.32
    figure = go.Figure(
        go.Scatter(
            x=frontier["volatility"],
            y=frontier["rolling_return"],
            mode="markers",
            text=frontier["scheme_name"],
            customdata=np.column_stack(
                [frontier["star_rating"], frontier["composite_score"], frontier["max_drawdown"]]
            ),
            marker={
                "size": marker_sizes,
                "color": frontier["star_rating"],
                "colorscale": [[0, "#F43F5E"], [0.5, "#F59E0B"], [1, "#10B981"]],
                "cmin": 1,
                "cmax": 5,
                "showscale": True,
                "colorbar": {"title": "Stars", "tickvals": [1, 2, 3, 4, 5]},
                "line": {"color": "rgba(255,255,255,.55)", "width": 1},
                "opacity": 0.9,
            },
            hovertemplate=(
                "<b>%{text}</b><br>Volatility %{x:.2f}%<br>3Y rolling return %{y:.2f}%"
                "<br>Rating %{customdata[0]:.0f} stars<br>Score %{customdata[1]:.1f}"
                "<br>Max drawdown %{customdata[2]:.2f}%<extra></extra>"
            ),
        )
    )
    median_volatility = float(frontier["volatility"].median())
    median_return = float(frontier["rolling_return"].median())
    figure.add_vline(x=median_volatility, line_dash="dash", line_color="rgba(156,163,175,.45)")
    figure.add_hline(y=median_return, line_dash="dash", line_color="rgba(156,163,175,.45)")
    figure.update_layout(
        title="Risk–Return Efficiency Frontier",
        xaxis_title="Annualized Volatility (%)",
        yaxis_title="3Y Rolling Return (%)",
        height=470,
    )
    st.plotly_chart(apply_modern_plotly_theme(figure), width="stretch")


def _render_radar_chart(rated: pd.DataFrame) -> None:
    code_to_name = {
        int(row["scheme_code"]): str(row["scheme_name"])
        for _, row in rated.iterrows()
    }
    codes = list(code_to_name)
    default_codes = codes[: min(3, len(codes))]
    selected_codes = st.multiselect(
        "Compare 2–4 funds",
        options=codes,
        default=default_codes,
        format_func=lambda code: code_to_name.get(int(code), str(code)),
        max_selections=4,
        key="radar_fund_selection",
    )
    if len(selected_codes) < 2:
        st.info("Select at least two funds to compare normalized profiles.")
        return

    labels = ["Return", "Sharpe", "Sortino", "Drawdown Protection", "Low TER"]
    score_columns = list(SCORE_COLUMNS.values())
    colors = [
        ("#10B981", "rgba(16,185,129,.20)"),
        ("#22D3EE", "rgba(34,211,238,.18)"),
        ("#F59E0B", "rgba(245,158,11,.18)"),
        ("#818CF8", "rgba(129,140,248,.18)"),
    ]
    figure = go.Figure()
    for index, code in enumerate(selected_codes):
        fund = rated.loc[rated["scheme_code"] == code].iloc[0]
        values = [float(fund[column]) for column in score_columns]
        line_color, fill_color = colors[index % len(colors)]
        figure.add_trace(
            go.Scatterpolar(
                r=values + [values[0]],
                theta=labels + [labels[0]],
                fill="toself",
                fillcolor=fill_color,
                line={"color": line_color, "width": 2.5},
                name=code_to_name[int(code)],
                opacity=0.85,
                hovertemplate="%{theta}: %{r:.1f} / 100<extra>%{fullData.name}</extra>",
            )
        )
    figure.update_layout(
        title="Multi-factor normalized profile",
        polar={
            "bgcolor": "rgba(17,24,39,.4)",
            "radialaxis": {"visible": True, "range": [0, 100], "gridcolor": "rgba(255,255,255,.08)", "tickfont": {"color": "#9CA3AF"}},
            "angularaxis": {"gridcolor": "rgba(255,255,255,.08)", "linecolor": "rgba(255,255,255,.10)", "tickfont": {"color": "#D1D5DB"}},
        },
        height=500,
    )
    st.plotly_chart(apply_modern_plotly_theme(figure), width="stretch")


def _render_growth_chart(
    peer_pool: list[dict[str, Any]], histories: dict[int, pd.DataFrame]
) -> None:
    initial_amount = st.number_input(
        "Starting lump sum (₹)",
        min_value=1_000,
        max_value=1_000_000,
        step=5_000,
        key="growth_initial_amount",
    )
    colors = ["#10B981", "#22D3EE", "#F59E0B", "#F43F5E", "#818CF8", "#A3E635"]
    figure = go.Figure()
    for index, fund in enumerate(peer_pool):
        history = histories.get(int(fund["scheme_code"]))
        if history is None or history.empty:
            continue
        values = history["nav"] / history["nav"].iloc[0] * initial_amount
        final_corpus = float(values.iloc[-1])
        color = colors[index % len(colors)]
        figure.add_trace(
            go.Scatter(
                x=history["date"],
                y=values,
                mode="lines",
                name=f"{fund['scheme_name']} · ₹{final_corpus:,.0f}",
                line={"color": color, "width": 2.5, "shape": "spline"},
                customdata=np.full(len(values), final_corpus),
                hovertemplate=(
                    "%{x|%d %b %Y}<br>Value ₹%{y:,.0f}"
                    "<br>Final corpus ₹%{customdata:,.0f}<extra>%{fullData.name}</extra>"
                ),
            )
        )
    figure.update_layout(
        title=f"Growth of ₹{initial_amount:,.0f}",
        xaxis={
            "title": "Date",
            "rangeselector": {
                "buttons": [
                    {"count": 1, "label": "1Y", "step": "year", "stepmode": "backward"},
                    {"count": 3, "label": "3Y", "step": "year", "stepmode": "backward"},
                    {"count": 5, "label": "5Y", "step": "year", "stepmode": "backward"},
                    {"label": "ALL", "step": "all"},
                ],
                "bgcolor": "#111827",
                "activecolor": "#065F46",
                "font": {"color": "#D1D5DB"},
            },
            "rangeslider": {"visible": True, "bgcolor": "rgba(17,24,39,.65)"},
        },
        yaxis_title="Corpus value (₹)",
        height=480,
    )
    st.plotly_chart(apply_modern_plotly_theme(figure), width="stretch")


def _render_drawdown_chart(
    peer_pool: list[dict[str, Any]], histories: dict[int, pd.DataFrame]
) -> None:
    colors = ["#10B981", "#22D3EE", "#F59E0B", "#F43F5E", "#818CF8", "#A3E635"]
    figure = go.Figure()
    for index, fund in enumerate(peer_pool):
        history = histories.get(int(fund["scheme_code"]))
        if history is None or history.empty:
            continue
        drawdown = (history["nav"] / history["nav"].cummax() - 1) * 100
        color = colors[index % len(colors)]
        rgb = tuple(int(color[offset:offset + 2], 16) for offset in (1, 3, 5))
        figure.add_trace(
            go.Scatter(
                x=history["date"],
                y=drawdown,
                mode="lines",
                name=fund["scheme_name"],
                line={"color": color, "width": 2, "shape": "spline"},
                fill="tozeroy",
                fillcolor=f"rgba({rgb[0]},{rgb[1]},{rgb[2]},.10)",
                hovertemplate="%{x|%d %b %Y}<br>Drawdown %{y:.2f}%<extra>%{fullData.name}</extra>",
            )
        )
    figure.update_layout(
        title="Underwater drawdown horizon",
        xaxis={"title": "Date", "showspikes": True, "spikemode": "across", "spikesnap": "cursor", "spikethickness": 1, "spikecolor": "rgba(156,163,175,.55)"},
        yaxis_title="Peak-to-trough drawdown (%)",
        height=450,
    )
    st.plotly_chart(apply_modern_plotly_theme(figure), width="stretch")


def _reset_weights() -> None:
    st.session_state["risk_profile"] = "Balanced"
    for metric, value in PRESETS["Balanced"].items():
        st.session_state[WEIGHT_KEYS[metric]] = value


def _render_weight_allocation(weights: dict[str, float]) -> None:
    colors = ["#10B981", "#22D3EE", "#818CF8", "#F43F5E", "#F59E0B"]
    figure = go.Figure()
    for index, (metric, share) in enumerate(weights.items()):
        figure.add_trace(
            go.Bar(
                x=[share * 100],
                y=["Allocation"],
                orientation="h",
                name=WEIGHT_LABELS[metric],
                marker_color=colors[index],
                text=f"{share:.0%}",
                textposition="inside",
                insidetextfont={"size": 10, "color": "#07110F"},
                hovertemplate=f"{WEIGHT_LABELS[metric]}: %{{x:.1f}}%<extra></extra>",
            )
        )
    figure.update_layout(
        barmode="stack",
        height=82,
        margin={"l": 0, "r": 0, "t": 4, "b": 4},
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    figure.update_xaxes(range=[0, 100], visible=False, fixedrange=True)
    figure.update_yaxes(visible=False, fixedrange=True)
    st.plotly_chart(figure, width="stretch", config={"displayModeBar": False})
    st.caption(" · ".join(
        f"{WEIGHT_LABELS[metric].replace('3Y ', '')}: {share:.0%}"
        for metric, share in weights.items()
    ))


def _format_lakh(value: float) -> str:
    return f"₹{value / 100_000:,.2f} L"


def _format_xirr(value: float) -> str:
    return "N/A" if not np.isfinite(value) else f"{value * 100:.2f}%"


def _load_simulator_history(scheme_code: int, years: int) -> tuple[pd.DataFrame, str | None]:
    result = fetch_scheme_history(scheme_code, years)
    return result["history"], result["error"]


def _sip_summary_card(title: str, main: str, detail: str, accent: str, badge: str = "") -> str:
    return f"""
    <div class="glass-card summary-card">
      <div class="summary-heading">{html.escape(title)}</div>
      <div class="summary-main" style="color:{accent}">{html.escape(main)}</div>
      <div class="summary-detail">{html.escape(detail)}</div>
      {f'<div class="ter-badge">{html.escape(badge)}</div>' if badge else ''}
    </div>
    """


def _render_sip_wealth_chart(
    trajectories: list[tuple[str, pd.DataFrame]],
) -> None:
    figure = go.Figure()
    palette = ["#10B981", "#22D3EE"]
    first_trajectory = next((frame for _, frame in trajectories if not frame.empty), None)
    if first_trajectory is not None:
        figure.add_trace(
            go.Scatter(
                x=first_trajectory["date"],
                y=first_trajectory["total_invested"],
                name="Cumulative invested capital",
                mode="lines",
                line={"color": "#94A3B8", "width": 2, "dash": "dash"},
                hovertemplate="%{x|%d %b %Y}<br>Invested ₹%{y:,.0f}<extra></extra>",
            )
        )
    for index, (name, trajectory) in enumerate(trajectories):
        if trajectory.empty:
            continue
        color = palette[index % len(palette)]
        figure.add_trace(
            go.Scatter(
                x=trajectory["date"],
                y=trajectory["market_value"],
                name=f"{name} · gross value",
                mode="lines",
                line={"color": color, "width": 2.8, "shape": "spline"},
                fill="tozeroy",
                fillcolor="rgba(16,185,129,.10)" if index == 0 else "rgba(34,211,238,.08)",
                hovertemplate="%{x|%d %b %Y}<br>Portfolio ₹%{y:,.0f}<extra>%{fullData.name}</extra>",
            )
        )
    figure.update_layout(title="SIP wealth compounding", xaxis_title="Date", yaxis_title="Portfolio value (₹)", height=420)
    st.plotly_chart(apply_modern_plotly_theme(figure), width="stretch")


def _render_post_tax_waterfall(post_tax: dict[str, Any]) -> None:
    figure = go.Figure(
        go.Waterfall(
            measure=["absolute", "relative", "relative", "relative", "relative", "total"],
            x=[
                "Gross corpus",
                "Exit load",
                "STCG tax · 20%",
                "LTCG tax · 12.5%",
                "4% cess",
                "Net take-home",
            ],
            y=[
                post_tax["gross_corpus"],
                -post_tax["total_exit_load"],
                -post_tax["stcg_tax"],
                -post_tax["ltcg_tax"],
                -post_tax["cess"],
                post_tax["net_take_home_corpus"],
            ],
            connector={"line": {"color": "rgba(156,163,175,.35)"}},
            increasing={"marker": {"color": "#10B981"}},
            decreasing={"marker": {"color": "#F43F5E"}},
            totals={"marker": {"color": "#22D3EE"}},
            hovertemplate="%{x}<br>₹%{y:,.0f}<extra></extra>",
        )
    )
    figure.update_layout(title="Post-tax take-home waterfall", yaxis_title="Amount (₹)", height=400)
    st.plotly_chart(apply_modern_plotly_theme(figure), width="stretch")


@st.fragment
def _render_sip_simulator(peer_pool: list[dict[str, Any]]) -> None:
    st.markdown('<p class="section-kicker">SIP · step-up · redemption friction</p>', unsafe_allow_html=True)
    if not peer_pool:
        st.info("Add a fund to the peer pool before running the SIP simulator.")
        return

    code_to_fund = {int(fund["scheme_code"]): fund for fund in peer_pool}
    codes = list(code_to_fund)
    if st.session_state.get("sip_scheme_code") not in codes:
        st.session_state.pop("sip_scheme_code", None)
    first, second, third, fourth, fifth, sixth = st.columns(6)
    with first:
        scheme_code = st.selectbox(
            "Primary fund",
            options=codes,
            format_func=lambda code: code_to_fund[code]["scheme_name"],
            key="sip_scheme_code",
        )
    with second:
        monthly_sip = st.number_input(
            "Monthly SIP (₹)", 1_000, 100_000, 15_000, step=1_000, key="sip_monthly_amount"
        )
    with third:
        step_up = st.slider("Annual step-up", 0, 25, 10, key="sip_step_up")
    with fourth:
        horizon = st.selectbox("Horizon", [3, 5, 7, 10], index=1, format_func=lambda value: f"{value} years", key="sip_horizon")
    with fifth:
        exit_load_pct = st.slider("Exit load (%)", 0.0, 2.0, 1.0, 0.1, key="sip_exit_load")
    with sixth:
        compare = st.toggle("Compare a second fund", key="sip_compare_toggle")

    selected_codes = [int(scheme_code)]
    if compare and len(codes) > 1:
        comparison_codes = [code for code in codes if code != int(scheme_code)]
        with st.container():
            second_code = st.selectbox(
                "Comparison fund",
                comparison_codes,
                format_func=lambda code: code_to_fund[code]["scheme_name"],
                key="sip_comparison_scheme_code",
            )
        selected_codes.append(int(second_code))

    simulation_runs = []
    for code in selected_codes:
        fund = code_to_fund[code]
        history, error = _load_simulator_history(code, int(horizon))
        if error or history.empty:
            st.warning(f"{fund['scheme_name']}: {error or 'No usable NAV history for this horizon.'}")
            continue
        lots, trajectory, summary = simulate_sip(
            history,
            monthly_sip=float(monthly_sip),
            step_up_pct=float(step_up),
            sip_day=5,
            years=int(horizon),
        )
        post_tax = calculate_post_tax_takehome(
            lots,
            valuation_date=summary["valuation_date"],
            final_nav=summary["final_nav"],
            expense_ratio=float(fund.get("expense_ratio", 0.0)),
            exit_load_pct=float(exit_load_pct),
            exit_load_days=365,
            gross_corpus=summary["gross_corpus"],
            portfolio_trajectory=trajectory,
        )
        simulation_runs.append((fund, lots, trajectory, summary, post_tax))

    if not simulation_runs:
        st.info("No simulation could be calculated for the selected fund and horizon.")
        return

    primary_fund, lots, trajectory, summary, post_tax = simulation_runs[0]
    units_text = f"{summary['total_units']:,.3f} units"
    friction = post_tax["total_exit_load"] + post_tax["total_tax_payable"]
    summary_columns = st.columns(4)
    cards = [
        _sip_summary_card("Total invested principal", _format_lakh(summary["total_invested"]), units_text, "#F9FAFB"),
        _sip_summary_card("Pre-tax corpus", _format_lakh(summary["gross_corpus"]), f"{_format_xirr(summary['pre_tax_xirr'])} pre-tax XIRR", "#34D399"),
        _sip_summary_card("Total friction drag", _format_lakh(friction), f"Exit load + tax incl. ₹{post_tax['cess']:,.0f} cess", "#FDA4AF", f"Est. TER drag ₹{post_tax['estimated_ter_drag']:,.0f}"),
        _sip_summary_card("Net take-home", _format_lakh(post_tax["net_take_home_corpus"]), f"{_format_xirr(post_tax['post_tax_xirr'])} post-tax XIRR", "#34D399"),
    ]
    for column, card in zip(summary_columns, cards):
        with column:
            st.markdown(card, unsafe_allow_html=True)

    if len(simulation_runs) > 1:
        second_fund, _, _, second_summary, second_post = simulation_runs[1]
        st.caption(
            f"Comparison · {second_fund['scheme_name']}: gross {_format_lakh(second_summary['gross_corpus'])}, "
            f"net {_format_lakh(second_post['net_take_home_corpus'])}, post-tax XIRR {_format_xirr(second_post['post_tax_xirr'])}."
        )

    chart_column, waterfall_column = st.columns([1.25, 1])
    with chart_column:
        _render_sip_wealth_chart(
            [(fund["scheme_name"], run_trajectory) for fund, _, run_trajectory, _, _ in simulation_runs]
        )
    with waterfall_column:
        _render_post_tax_waterfall(post_tax)

    with st.expander("FIFO installment ledger", expanded=False):
        ledger = post_tax["ledger"].copy()
        ledger["holding_class"] = ledger["gain_type"]
        ledger_display = ledger[
            ["target_date", "purchase_date", "purchase_nav", "invested_amount", "units_allotted", "holding_days", "holding_class", "exit_load", "capital_gain", "estimated_lot_tax"]
        ].rename(
            columns={
                "target_date": "Target SIP Date",
                "purchase_date": "NAV Purchase Date",
                "purchase_nav": "Purchase NAV",
                "invested_amount": "Invested (₹)",
                "units_allotted": "Units",
                "holding_days": "Holding Days",
                "holding_class": "Tax Class",
                "exit_load": "Exit Load (₹)",
                "capital_gain": "Capital Gain (₹)",
                "estimated_lot_tax": "Allocated Tax + Cess (₹)",
            }
        )
        st.dataframe(
            ledger_display,
            width="stretch",
            hide_index=True,
            column_config={
                "Target SIP Date": st.column_config.DateColumn(format="DD MMM YYYY"),
                "NAV Purchase Date": st.column_config.DateColumn(format="DD MMM YYYY"),
                "Purchase NAV": st.column_config.NumberColumn(format="%.4f"),
                "Invested (₹)": st.column_config.NumberColumn(format="₹%.2f"),
                "Units": st.column_config.NumberColumn(format="%.5f"),
                "Tax Class": st.column_config.TextColumn("Tax Class", width="small"),
                "Exit Load (₹)": st.column_config.NumberColumn(format="₹%.2f"),
                "Capital Gain (₹)": st.column_config.NumberColumn(format="₹%.2f"),
                "Allocated Tax + Cess (₹)": st.column_config.NumberColumn(format="₹%.2f"),
            },
        )


@st.fragment
def _render_star_trap_backtester(
    peer_pool: list[dict[str, Any]], weights: dict[str, float], rf_rate: float
) -> None:
    st.markdown('<p class="section-kicker">Three-year historical time split · no look-ahead</p>', unsafe_allow_html=True)
    if not peer_pool:
        st.info("Add funds to the active peer pool to run the historical backtest.")
        return
    histories: dict[int, pd.DataFrame] = {}
    load_errors = []
    for fund in peer_pool:
        history, error = _load_simulator_history(int(fund["scheme_code"]), 10)
        if error or history.empty:
            load_errors.append(f"{fund['scheme_name']}: {error or 'No NAV history.'}")
        else:
            histories[int(fund["scheme_code"])] = history
    result = run_star_trap_backtest(histories, peer_pool, weights, rf_rate=rf_rate)
    for message in load_errors:
        st.warning(message)
    if result["excluded"]:
        st.info("Excluded for less than six years of usable history: " + ", ".join(result["excluded"]))
    results = result["results"]
    if results.empty:
        st.warning("At least six years of NAV history is required for a valid split backtest.")
        return

    summary = result["summary"]
    rho = summary["spearman_rho"]
    hit_rate = summary["five_star_hit_rate"]
    metric_columns = st.columns(3)
    metric_columns[0].metric("Rating predictiveness · Spearman ρ", "N/A" if not np.isfinite(rho) else f"{rho:.3f}")
    metric_columns[1].metric("5★ hit rate", "N/A" if not np.isfinite(hit_rate) else f"{hit_rate:.1f}%", "Beat peer median forward CAGR")
    metric_columns[2].metric("Star Trap alerts", str(summary["star_trap_count"]), f"Split date {result['split_date']:%d %b %Y}")

    display = results.copy()
    display["Past Rating"] = display["past_stars"].map(lambda value: "★" * int(value) + "☆" * (5 - int(value)))
    display["Current Rating"] = display["current_stars"].map(lambda value: "★" * int(value) + "☆" * (5 - int(value)))
    display["Rating Shift"] = display["rating_shift"].map(lambda value: f"{value:+d}★")
    display = display[
        ["scheme_name", "Past Rating", "Current Rating", "Rating Shift", "forward_3y_cagr", "forward_max_drawdown", "status"]
    ].rename(
        columns={
            "scheme_name": "Fund Name",
            "forward_3y_cagr": "Forward 3Y CAGR (%)",
            "forward_max_drawdown": "Forward Max Drawdown (%)",
            "status": "Status Badge",
        }
    )
    st.dataframe(
        display,
        width="stretch",
        hide_index=True,
        column_config={
            "Past Rating": st.column_config.TextColumn("Rating 3Y Ago (In-Sample)", width="medium"),
            "Current Rating": st.column_config.TextColumn("Current Rating (Out-of-Sample)", width="medium"),
            "Rating Shift": st.column_config.TextColumn("Rating Shift (Δ Stars)", width="small"),
            "Forward 3Y CAGR (%)": st.column_config.NumberColumn(format="%.2f %%"),
            "Forward Max Drawdown (%)": st.column_config.NumberColumn(format="%.2f %%"),
            "Status Badge": st.column_config.TextColumn(width="large"),
        },
    )

    score_max = max(100.0, float(results["past_composite_score"].max()))
    score_min = min(0.0, float(results["past_composite_score"].min()))
    forward_min = float(results["forward_3y_cagr"].min())
    median_forward = float(summary["median_forward_cagr"])
    forward_max = float(results["forward_3y_cagr"].max())
    score_fig = go.Figure()
    score_fig.add_shape(
        type="rect", x0=65, x1=score_max, y0=forward_min, y1=median_forward,
        fillcolor="rgba(244,63,94,.10)", line={"width": 0}, layer="below",
    )
    status_colors = {
        "⚠️ Star Trap": "#F43F5E",
        "✅ Consistent Compounder": "#10B981",
        "🚀 Rising Star": "#22D3EE",
        "➖ Neutral": "#9CA3AF",
    }
    for status, group in results.groupby("status"):
        score_fig.add_trace(
            go.Scatter(
                x=group["past_composite_score"],
                y=group["forward_3y_cagr"],
                mode="markers+text",
                text=group["scheme_name"].str.slice(0, 16),
                textposition="top center",
                name=status,
                marker={"size": 13, "color": status_colors.get(status, "#9CA3AF"), "line": {"color": "rgba(255,255,255,.7)", "width": 1}},
                hovertemplate="%{text}<br>Past score %{x:.1f}<br>Forward CAGR %{y:.2f}%<extra>%{fullData.name}</extra>",
            )
        )
    score_fig.add_vline(x=65, line_dash="dash", line_color="rgba(156,163,175,.55)")
    score_fig.add_hline(y=median_forward, line_dash="dash", line_color="rgba(156,163,175,.55)")
    score_fig.update_layout(
        title="In-sample score vs. forward CAGR · Star Trap Zone shaded",
        xaxis={"title": "Composite score 3Y ago", "range": [score_min, score_max + 5]},
        yaxis={"title": "Actual subsequent 3Y CAGR (%)", "range": [min(forward_min - 2, median_forward - 2), max(forward_max + 2, median_forward + 2)]},
        height=480,
    )
    st.plotly_chart(apply_modern_plotly_theme(score_fig), width="stretch")

    migration = go.Figure()
    migration.add_trace(go.Bar(x=results["scheme_name"], y=results["in_sample_cagr"], name="In-sample 3Y CAGR", marker_color="#818CF8"))
    migration.add_trace(go.Bar(x=results["scheme_name"], y=results["forward_3y_cagr"], name="Forward 3Y CAGR", marker_color="#10B981"))
    migration.update_layout(title="Three-year return migration", barmode="group", xaxis_title="Fund", yaxis_title="CAGR (%)", height=450)
    st.plotly_chart(apply_modern_plotly_theme(migration), width="stretch")


def _render_investor_simulators(peer_pool: list[dict[str, Any]], weights: dict[str, float], rf_rate: float) -> None:
    selected_view = st.segmented_control(
        "Simulator view",
        ["SIP & post-tax take-home", "Historical Star Trap backtest"],
        default="SIP & post-tax take-home",
        key="investor_simulator_view",
        width="stretch",
    )
    if selected_view == "Historical Star Trap backtest":
        _render_star_trap_backtester(peer_pool, weights, rf_rate)
    else:
        _render_sip_simulator(peer_pool)


def _sync_regulatory_peer_data(peer_pool: list[dict[str, Any]]) -> None:
    defaults = default_liquidity_metadata(peer_pool)
    current = st.session_state.get("regulatory_liquidity_metadata")
    current = current.copy() if isinstance(current, pd.DataFrame) else pd.DataFrame()
    if current.empty:
        current = defaults
    else:
        if "scheme_code" not in current:
            current["scheme_code"] = np.nan
        existing_codes = set(pd.to_numeric(current["scheme_code"], errors="coerce").dropna().astype(int))
        new_rows = defaults.loc[~defaults["scheme_code"].isin(existing_codes)]
        current = pd.concat([current, new_rows], ignore_index=True)
    st.session_state["regulatory_liquidity_metadata"] = current

    default_holdings = default_holdings_for_peer_pool(peer_pool)
    existing_holdings = st.session_state.get("regulatory_holdings")
    existing_holdings = existing_holdings.copy() if isinstance(existing_holdings, pd.DataFrame) else pd.DataFrame()
    if existing_holdings.empty:
        existing_holdings = default_holdings
    elif not default_holdings.empty:
        existing_names = set(existing_holdings["fund_name"].astype(str))
        add_names = set(default_holdings["fund_name"].astype(str)) - existing_names
        existing_holdings = pd.concat(
            [existing_holdings, default_holdings.loc[default_holdings["fund_name"].isin(add_names)]],
            ignore_index=True,
        )
    st.session_state["regulatory_holdings"] = existing_holdings


def _render_liquidity_monitor(peer_pool: list[dict[str, Any]], rated: pd.DataFrame) -> None:
    st.markdown('<p class="section-kicker">SEBI/AMFI liquidity stress monitor</p>', unsafe_allow_html=True)
    st.caption("Seed values are illustrative estimates for exploration, not official fund disclosures. Replace with each AMC's published stress-test data.")
    control_columns = st.columns([1.5, 1, 1])
    with control_columns[0]:
        st.toggle(
            "Apply SEBI Illiquidity Penalty to Global Star Ratings",
            key="regulatory_apply_penalty",
            help="When enabled, deduct up to the selected penalty from composite scores above the liquidation-day threshold.",
        )
    with control_columns[1]:
        st.slider(
            "Max Acceptable Days for 50% Liquidation",
            min_value=1.0,
            max_value=30.0,
            step=0.5,
            key="regulatory_penalty_threshold",
        )
    with control_columns[2]:
        st.slider(
            "SEBI Liquidity Safety Weight (max penalty points)",
            min_value=0.0,
            max_value=15.0,
            step=1.0,
            key="regulatory_penalty_max",
        )

    with st.expander("Edit liquidity stress-test metadata", expanded=False):
        editor_frame = st.session_state["regulatory_liquidity_metadata"].copy()
        edited = st.data_editor(
            editor_frame,
            key="regulatory_liquidity_editor",
            num_rows="dynamic",
            hide_index=True,
            width="stretch",
            column_config={
                "scheme_code": st.column_config.NumberColumn("Scheme Code", disabled=True, format="%d"),
                "fund_name": st.column_config.TextColumn("Fund Name"),
                "aum_cr": st.column_config.NumberColumn("AUM (₹ Cr)", min_value=0.0, format="%.1f"),
                "days_to_liquidate_25pct": st.column_config.NumberColumn("Days to Liquidate 25%", min_value=0.0, format="%.1f"),
                "days_to_liquidate_50pct": st.column_config.NumberColumn("Days to Liquidate 50%", min_value=0.0, format="%.1f"),
                "cash_and_equivalents_pct": st.column_config.NumberColumn("Cash / Equivalents (%)", min_value=0.0, max_value=100.0, format="%.1f"),
                "small_mid_cap_exposure_pct": st.column_config.NumberColumn("Small / Mid Cap (%)", min_value=0.0, max_value=100.0, format="%.1f"),
                "top_10_investor_concentration_pct": st.column_config.NumberColumn("Top-10 Investor Concentration (%)", min_value=0.0, max_value=100.0, format="%.1f"),
            },
        )
    if not edited.equals(st.session_state["regulatory_liquidity_metadata"]):
        st.session_state["regulatory_liquidity_metadata"] = edited.copy()

    scored = compute_sebi_liquidity_scores(st.session_state["regulatory_liquidity_metadata"])
    if scored.empty:
        st.info("Add liquidity disclosure rows to view the stress monitor.")
        return
    scored = scored.dropna(subset=["days_to_liquidate_25pct", "days_to_liquidate_50pct"], how="all")
    if scored.empty:
        st.info("Enter liquidation-day estimates for at least one fund.")
        return
    if st.session_state["regulatory_apply_penalty"] and not rated.empty:
        st.caption(f"Global ratings apply a liquidity deduction capped at {st.session_state['regulatory_penalty_max']:.0f} composite points.")
        if "illiquidity_penalty" in rated:
            st.dataframe(
                rated[["scheme_name", "unadjusted_composite_score", "illiquidity_penalty", "composite_score", "star_display"]].rename(
                    columns={"scheme_name": "Fund", "unadjusted_composite_score": "Base Score", "illiquidity_penalty": "Liquidity Deduction", "composite_score": "Adjusted Score", "star_display": "Rating"}
                ),
                hide_index=True,
                width="stretch",
            )

    st.dataframe(
        scored[["fund_name", "aum_cr", "days_to_liquidate_25pct", "days_to_liquidate_50pct", "liquidity_score", "stress_tier"]].rename(
            columns={"fund_name": "Fund", "aum_cr": "AUM (₹ Cr)", "days_to_liquidate_25pct": "Days · 25%", "days_to_liquidate_50pct": "Days · 50%", "liquidity_score": "Liquidity Score", "stress_tier": "Stress Tier"}
        ),
        width="stretch",
        hide_index=True,
        column_config={
            "Liquidity Score": st.column_config.ProgressColumn("Liquidity Score", min_value=0, max_value=100, format="%.1f"),
            "AUM (₹ Cr)": st.column_config.NumberColumn(format="%.0f"),
            "Days · 25%": st.column_config.NumberColumn(format="%.1f days"),
            "Days · 50%": st.column_config.NumberColumn(format="%.1f days"),
        },
    )

    bar = go.Figure()
    bar.add_trace(go.Bar(y=scored["fund_name"], x=scored["days_to_liquidate_25pct"], name="25% Portfolio", orientation="h", marker_color="#22D3EE"))
    bar.add_trace(go.Bar(y=scored["fund_name"], x=scored["days_to_liquidate_50pct"], name="50% Portfolio", orientation="h", marker_color="#F59E0B"))
    bar.add_vline(x=float(st.session_state["regulatory_penalty_threshold"]), line_dash="dash", line_color="#F43F5E", annotation_text="Penalty threshold")
    bar.update_layout(title="SEBI stress-test liquidation horizon", barmode="group", xaxis_title="Trading days to liquidate", height=390)
    st.plotly_chart(apply_modern_plotly_theme(bar), width="stretch")

    bubble = go.Figure(
        go.Scatter(
            x=scored["aum_cr"],
            y=scored["days_to_liquidate_50pct"],
            mode="markers+text",
            text=scored["fund_name"].str.slice(0, 20),
            textposition="top center",
            marker={"size": 12 + pd.to_numeric(scored["small_mid_cap_exposure_pct"], errors="coerce").fillna(0) * 0.35, "color": scored["liquidity_score"], "colorscale": "Viridis", "cmin": 0, "cmax": 100, "showscale": True, "colorbar": {"title": "Score"}},
            hovertemplate="%{text}<br>AUM ₹%{x:,.0f} Cr<br>50% liquidation %{y:.1f} days<extra></extra>",
        )
    )
    bubble.update_layout(title="AUM size vs. liquidation tail", xaxis_title="AUM (₹ Crores)", yaxis_title="Days to liquidate 50%", height=390)
    st.plotly_chart(apply_modern_plotly_theme(bubble), width="stretch")


def _render_holdings_intelligence(peer_pool: list[dict[str, Any]]) -> None:
    st.markdown('<p class="section-kicker">Portfolio holdings overlap & diversification</p>', unsafe_allow_html=True)
    st.caption("Pre-seeded holdings are illustrative approximations, not current official disclosures. Upload AMC factsheet holdings for precise overlap estimates.")
    with st.expander("Upload custom holdings CSV", expanded=False):
        uploaded = st.file_uploader("CSV columns: fund_name, ticker, stock_name, sector, weight_pct", type=["csv"], key="regulatory_holdings_csv")
        if uploaded is not None:
            try:
                uploaded_frame = parse_uploaded_holdings_csv(uploaded)
                old = st.session_state["regulatory_holdings"]
                replace_names = set(uploaded_frame["fund_name"].unique())
                retained = old.loc[~old["fund_name"].isin(replace_names)] if not old.empty else old
                st.session_state["regulatory_holdings"] = pd.concat([retained, uploaded_frame], ignore_index=True)
                st.success(f"Loaded {len(uploaded_frame)} holding rows across {len(replace_names)} funds.")
            except (ValueError, pd.errors.ParserError) as error:
                st.error(str(error))

    holdings = st.session_state["regulatory_holdings"].copy()
    overlap = compute_holdings_overlap(holdings)
    funds = list(overlap.index)
    if len(funds) < 2:
        st.info("At least two funds with holdings data are needed for overlap analysis.")
        return
    selected_funds = st.multiselect("Funds in your proposed basket", funds, default=funds[: min(3, len(funds))], key="regulatory_basket_funds")
    if not selected_funds:
        st.info("Select one or more funds to calculate basket diversification.")
        return
    selector_a, selector_b = st.columns(2)
    with selector_a:
        fund_a = st.selectbox("Fund A", funds, index=0, key="regulatory_fund_a")
    with selector_b:
        fund_b_options = [name for name in funds if name != fund_a]
        fund_b = st.selectbox("Fund B", fund_b_options, index=0, key="regulatory_fund_b")

    st.markdown("**Basket allocations (%)**")
    allocation_cols = st.columns(min(4, len(selected_funds)))
    allocations = {}
    default_allocation = 100.0 / len(selected_funds)
    for index, fund_name in enumerate(selected_funds):
        with allocation_cols[index % len(allocation_cols)]:
            allocations[fund_name] = st.number_input(
                fund_name,
                min_value=0.0,
                max_value=100.0,
                value=round(default_allocation, 1),
                step=5.0,
                key=f"regulatory_allocation_{fund_name}",
            )
    diversification = calculate_portfolio_diversification_score(selected_funds, allocations, holdings)
    pairwise_overlap = float(overlap.loc[fund_a, fund_b])
    breakdown = common_stocks_breakdown(holdings, fund_a, fund_b)
    unique_counts = holdings.loc[holdings["fund_name"].isin(selected_funds) & (holdings["ticker"] != "CASH")].groupby("ticker")["fund_name"].nunique()
    unique_stocks = int((unique_counts == 1).sum())
    redundant_stocks = int((unique_counts > 1).sum())
    top_overlap = breakdown.iloc[0] if not breakdown.empty else None
    top_overlap_text = f"{top_overlap['stock_name']} · {top_overlap['weight_in_A (%)'] + top_overlap['weight_in_B (%)']:.1f}% combined" if top_overlap is not None else "No common holdings"

    kpis = st.columns(4)
    kpis[0].metric("Pairwise Overlap", f"{pairwise_overlap:.1f}%", f"{fund_a.split(' Fund')[0]} / {fund_b.split(' Fund')[0]}")
    kpis[1].metric("Unique vs Redundant Stocks", f"{unique_stocks} unique", f"{redundant_stocks} shared tickers")
    kpis[2].metric("Top Overlapping Stock", top_overlap_text)
    kpis[3].metric("True Diversification Score", f"{diversification['diversification_score']:.1f} / 100", f"Effective constituents {diversification['effective_number_of_constituents']:.1f}")

    heatmap = go.Figure(
        go.Heatmap(
            z=overlap.to_numpy(),
            x=overlap.columns,
            y=overlap.index,
            text=np.round(overlap.to_numpy(), 1),
            texttemplate="%{text:.1f}%",
            zmin=0,
            zmax=100,
            colorscale=[[0, "#0B0F19"], [0.2, "#164E63"], [0.5, "#F59E0B"], [1, "#F43F5E"]],
            colorbar={"title": "Overlap %"},
            hovertemplate="%{y}<br>%{x}: %{z:.1f}% overlap<extra></extra>",
        )
    )
    heatmap.update_layout(title="Pairwise holdings overlap matrix", height=450, xaxis={"tickangle": -35})
    st.plotly_chart(apply_modern_plotly_theme(heatmap), width="stretch")

    deep_dive, sectors_column = st.columns([1.2, 1])
    with deep_dive:
        if breakdown.empty:
            st.info("No common stock holdings for this pair.")
        else:
            butterfly = go.Figure()
            butterfly.add_trace(go.Bar(y=breakdown["stock_name"], x=breakdown["weight_in_A (%)"], name=fund_a, orientation="h", marker_color="#22D3EE"))
            butterfly.add_trace(go.Bar(y=breakdown["stock_name"], x=breakdown["weight_in_B (%)"], name=fund_b, orientation="h", marker_color="#10B981"))
            butterfly.add_trace(go.Bar(y=breakdown["stock_name"], x=breakdown["overlapping_weight (%)"], name="Intersection", orientation="h", marker_color="#F59E0B", opacity=0.8))
            butterfly.update_layout(title="Common stock weights", barmode="group", xaxis_title="Portfolio weight (%)", height=470)
            st.plotly_chart(apply_modern_plotly_theme(butterfly), width="stretch")
            st.dataframe(breakdown.head(10), hide_index=True, width="stretch")
    with sectors_column:
        sector_data = diversification["sector_exposure"]
        if sector_data.empty:
            st.info("Sector data is unavailable for this basket.")
        else:
            treemap = go.Figure(go.Treemap(labels=sector_data["sector"], parents=[""] * len(sector_data), values=sector_data["weight_pct"], marker={"colors": sector_data["weight_pct"], "colorscale": "Viridis", "line": {"color": "#0F172A", "width": 2}}, texttemplate="%{label}<br>%{value:.1f}%", hovertemplate="%{label}<br>%{value:.1f}% exposure<extra></extra>"))
            treemap.update_layout(title="Combined sector concentration", height=400)
            st.plotly_chart(apply_modern_plotly_theme(treemap), width="stretch")
            st.dataframe(sector_data.rename(columns={"sector": "Sector", "weight_pct": "Basket Weight (%)"}), hide_index=True, width="stretch")


def _render_regime_slicer(
    peer_pool: list[dict[str, Any]],
    rated: pd.DataFrame,
    weights: dict[str, float],
    rf_rate: float,
) -> None:
    st.markdown('<p class="section-kicker">Market regime rating slicer</p>', unsafe_allow_html=True)
    regimes = [*HISTORICAL_REGIMES, *MONTHLY_REGIMES, "Custom Date Window"]
    selected_regime = st.selectbox("Market regime", regimes, key="regulatory_market_regime")
    if not peer_pool:
        st.info("Add funds to the active peer pool to evaluate market regimes.")
        return
    histories: dict[int, pd.DataFrame] = {}
    failures = []
    for fund in peer_pool:
        response = fetch_scheme_history(int(fund["scheme_code"]), 10)
        if response["error"] or response["history"].empty:
            failures.append(f"{fund['scheme_name']}: {response['error'] or 'No NAV history'}")
        else:
            histories[int(fund["scheme_code"])] = response["history"]
    for failure in failures:
        st.warning(failure)
    if not histories:
        st.warning("No fund NAV history is available for regime analysis.")
        return
    all_dates = pd.concat([history["date"] for history in histories.values()])
    start_date = pd.Timestamp(all_dates.min()).normalize()
    end_date = pd.Timestamp(all_dates.max()).normalize()
    benchmark = fetch_nifty_benchmark(start_date.strftime("%Y-%m-%d"), (end_date + pd.Timedelta(days=1)).strftime("%Y-%m-%d"))
    custom_start = custom_end = None
    if selected_regime == "Custom Date Window":
        custom_start, custom_end = st.date_input(
            "Custom date range",
            value=(max(start_date.date(), (end_date - pd.DateOffset(years=1)).date()), end_date.date()),
            min_value=start_date.date(),
            max_value=end_date.date(),
            key="regulatory_custom_regime_dates",
        )
    regime_result = evaluate_funds_by_regime(
        histories,
        peer_pool,
        weights,
        selected_regime,
        benchmark_df=benchmark,
        custom_start=custom_start,
        custom_end=custom_end,
        rf_rate=rf_rate,
    )
    if regime_result.get("error"):
        st.info(regime_result["error"])
        return
    st.caption(f"Benchmark source: {regime_result['benchmark_source']}. Regime stars are re-normalized only among funds with data in this slice.")
    result = regime_result["results"]
    full_ratings = rated.set_index("scheme_code")["star_display"].to_dict() if not rated.empty else {}
    result = result.copy()
    result["full_cycle_rating"] = result["scheme_code"].map(full_ratings).fillna("N/A")
    full_numeric = rated.set_index("scheme_code")["star_rating"].to_dict() if not rated.empty else {}
    result["full_cycle_stars"] = result["scheme_code"].map(full_numeric)
    result["rating_delta"] = result["regime_star_rating"] - result["full_cycle_stars"]
    display = result[["scheme_name", "full_cycle_rating", "regime_star_display", "rating_delta", "regime_annualized_return", "regime_max_drawdown", "upside_capture_ratio", "downside_capture_ratio"]].rename(
        columns={
            "scheme_name": "Fund Name",
            "full_cycle_rating": "Full-Cycle Rating (★)",
            "regime_star_display": "Regime Rating (★)",
            "rating_delta": "Rating Delta (Δ)",
            "regime_annualized_return": "Regime Return (%)",
            "regime_max_drawdown": "Regime Max Drawdown (%)",
            "upside_capture_ratio": "Upside Capture (%)",
            "downside_capture_ratio": "Downside Capture (%)",
        }
    )
    st.dataframe(
        display,
        width="stretch",
        hide_index=True,
        column_config={
            "Full-Cycle Rating (★)": st.column_config.TextColumn(width="medium"),
            "Regime Rating (★)": st.column_config.TextColumn(width="medium"),
            "Rating Delta (Δ)": st.column_config.NumberColumn(format="%+.0f ★"),
            "Regime Return (%)": st.column_config.NumberColumn(format="%.2f %%"),
            "Regime Max Drawdown (%)": st.column_config.NumberColumn(format="%.2f %%"),
            "Upside Capture (%)": st.column_config.NumberColumn(format="%.1f %%"),
            "Downside Capture (%)": st.column_config.NumberColumn(format="%.1f %%"),
        },
    )

    capture = result.dropna(subset=["downside_capture_ratio", "upside_capture_ratio"])
    if not capture.empty:
        scatter = go.Figure()
        x_min = min(0.0, float(capture["downside_capture_ratio"].min()) - 10)
        y_max = max(120.0, float(capture["upside_capture_ratio"].max()) + 10)
        scatter.add_shape(type="rect", x0=x_min, x1=100, y0=100, y1=y_max, fillcolor="rgba(16,185,129,.10)", line={"width": 0}, layer="below")
        scatter.add_trace(go.Scatter(x=capture["downside_capture_ratio"], y=capture["upside_capture_ratio"], mode="markers+text", text=capture["scheme_name"].str.slice(0, 18), textposition="top center", marker={"size": 13, "color": capture["regime_star_rating"], "colorscale": "Viridis", "cmin": 1, "cmax": 5, "showscale": True}, hovertemplate="%{text}<br>Downside %{x:.1f}%<br>Upside %{y:.1f}%<extra></extra>"))
        scatter.add_vline(x=100, line_dash="dash", line_color="#94A3B8")
        scatter.add_hline(y=100, line_dash="dash", line_color="#94A3B8")
        scatter.update_layout(title="Capture ratio quadrant · All-Weather Alpha shaded", xaxis_title="Downside Capture (%) · lower is better", yaxis_title="Upside Capture (%) · higher is better", height=450)
        st.plotly_chart(apply_modern_plotly_theme(scatter), width="stretch")
    else:
        st.info("Benchmark capture ratios are unavailable for this date window.")

    migration_values = {}
    for bucket in MONTHLY_REGIMES:
        bucket_result = evaluate_funds_by_regime(histories, peer_pool, weights, bucket, benchmark_df=benchmark, rf_rate=rf_rate)
        bucket_frame = bucket_result.get("results", pd.DataFrame())
        if not bucket_frame.empty:
            migration_values[bucket] = bucket_frame.set_index("scheme_name")["regime_star_rating"]
    if migration_values:
        migration = pd.DataFrame(migration_values).reindex(result["scheme_name"].tolist())
        migration.index = result["scheme_name"].tolist()
        figure = go.Figure(go.Heatmap(z=migration.to_numpy(), x=migration.columns, y=migration.index, text=migration.to_numpy(), texttemplate="%{text:.0f}★", zmin=1, zmax=5, colorscale=[[0, "#1E293B"], [0.5, "#F59E0B"], [1, "#10B981"]], colorbar={"title": "Stars"}, hovertemplate="%{y}<br>%{x}: %{z:.0f} stars<extra></extra>"))
        figure.update_layout(title="Regime star-rating migration", height=380)
        st.plotly_chart(apply_modern_plotly_theme(figure), width="stretch")


def _render_regulatory_intelligence(
    peer_pool: list[dict[str, Any]],
    rated: pd.DataFrame,
    weights: dict[str, float],
    rf_rate: float,
) -> None:
    _sync_regulatory_peer_data(peer_pool)
    view = st.segmented_control(
        "Portfolio & regulatory view",
        ["SEBI Liquidity Monitor", "Holdings Overlap", "Market Regimes"],
        default="SEBI Liquidity Monitor",
        key="regulatory_view",
        width="stretch",
    )
    if view == "Holdings Overlap":
        _render_holdings_intelligence(peer_pool)
    elif view == "Market Regimes":
        _render_regime_slicer(peer_pool, rated, weights, rf_rate)
    else:
        _render_liquidity_monitor(peer_pool, rated)


@st.fragment
def _enhance_with_advanced_metrics(
    rated: pd.DataFrame,
    histories: dict[int, pd.DataFrame],
    peer_pool: list[dict[str, Any]],
    rf_rate: float,
    benchmark_source: str,
) -> pd.DataFrame:
    """Attach benchmark-relative diagnostics without mutating the main score engine."""
    if rated.empty:
        return rated

    peer_by_code = {int(fund["scheme_code"]): fund for fund in peer_pool}
    enriched = rated.copy()
    for column in [
        "beta",
        "jensens_alpha",
        "rolling_beat_rate",
        "high_consistency",
        "upside_capture",
        "downside_capture",
        "recovery_days",
        "ulcer_index",
    ]:
        enriched[column] = np.nan
    enriched["high_consistency"] = False

    benchmark_df = pd.DataFrame(columns=["date", "close"])
    if benchmark_source == "Nifty 50 (^NSEI)" and histories:
        benchmark_start = min(pd.to_datetime(history["date"]).min() for history in histories.values() if not history.empty)
        benchmark_end = max(pd.to_datetime(history["date"]).max() for history in histories.values() if not history.empty)
        benchmark_df = fetch_nifty_benchmark(
            benchmark_start.strftime("%Y-%m-%d"),
            (benchmark_end + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
        )

    for _, row in enriched.iterrows():
        code = int(row["scheme_code"])
        history = histories.get(code, pd.DataFrame())
        if history.empty:
            continue
        fund_nav = history.set_index("date")["nav"].sort_index()
        if fund_nav.empty:
            continue
        if code in peer_by_code:
            fund_category = str(peer_by_code[code].get("scheme_category") or row.get("scheme_category") or "").strip()
        else:
            fund_category = str(row.get("scheme_category") or "").strip()

        category_peers: dict[str, pd.Series] = {}
        for peer in peer_pool:
            peer_code = int(peer["scheme_code"])
            if peer_code == code:
                continue
            peer_history = histories.get(peer_code)
            if peer_history is None or peer_history.empty:
                continue
            peer_category = str(peer.get("scheme_category") or "").strip()
            if fund_category and peer_category and peer_category != fund_category:
                continue
            category_peers[str(peer.get("scheme_name", peer_code))] = peer_history.set_index("date")["nav"].sort_index()

        benchmark_nav = pd.Series(dtype=float)
        if benchmark_source == "Category peer median" and category_peers:
            peer_returns = pd.concat(
                [series.pct_change().rename(name) for name, series in category_peers.items()],
                axis=1,
            ).median(axis=1).dropna()
            if not peer_returns.empty:
                benchmark_nav = (1 + peer_returns).cumprod() * 100
        elif not benchmark_df.empty:
            benchmark_nav = benchmark_df.set_index("date")["close"].sort_index()

        if not benchmark_nav.empty:
            benchmark_series = fund_nav.reindex(benchmark_nav.index).dropna()
            if len(benchmark_series) >= 2:
                aligned_benchmark = benchmark_nav.reindex(benchmark_series.index).dropna()
                if not aligned_benchmark.empty:
                    jensen = calculate_jensen_alpha_beta(
                        benchmark_series,
                        aligned_benchmark,
                        risk_free_rate=float(rf_rate),
                    )
                    enriched.at[row.name, "beta"] = jensen.get("beta")
                    enriched.at[row.name, "jensens_alpha"] = jensen.get("jensens_alpha")
                    capture = calculate_capture_ratios(benchmark_series, aligned_benchmark)
                    enriched.at[row.name, "upside_capture"] = capture.get("upside_capture")
                    enriched.at[row.name, "downside_capture"] = capture.get("downside_capture")

                drawdown = calculate_drawdown_recovery(fund_nav)
                enriched.at[row.name, "recovery_days"] = drawdown.get("recovery_days")
                enriched.at[row.name, "ulcer_index"] = drawdown.get("ulcer_index")

        rolling = calculate_rolling_beat_rate(fund_nav, category_peers)
        enriched.at[row.name, "rolling_beat_rate"] = rolling.get("beat_rate_pct")
        enriched.at[row.name, "high_consistency"] = rolling.get("high_consistency", False)

    return enriched


def _dashboard_fragment() -> None:
    with st.sidebar:
        st.markdown('<p class="section-kicker">Portfolio lens</p>', unsafe_allow_html=True)
        st.segmented_control(
            "Risk profile",
            options=[*PRESETS, "Custom"],
            key="risk_profile",
            on_change=_apply_profile_preset,
            width="stretch",
        )
        st.markdown('<p class="section-title">Factor weights</p>', unsafe_allow_html=True)
        for metric, label in WEIGHT_LABELS.items():
            st.slider(
                label,
                min_value=0,
                max_value=100,
                step=1,
                key=WEIGHT_KEYS[metric],
                on_change=_mark_profile_custom,
                help={
                    "rolling_return": "Rewards sustained three-year rolling annualized growth.",
                    "sharpe": "Rewards excess return per unit of total volatility.",
                    "sortino": "Rewards excess return while focusing on downside volatility.",
                    "max_drawdown": "Higher weight favors funds with smaller peak-to-trough losses.",
                    "expense_ratio": "Higher weight favors lower ongoing fund costs.",
                }[metric],
            )

        normalized_weights = normalize_weights(_current_weights())
        st.markdown('<p class="section-kicker">Live allocation</p>', unsafe_allow_html=True)
        _render_weight_allocation(normalized_weights)

        st.selectbox(
            "Lookback period",
            options=[3, 5, 10],
            format_func=lambda years: f"{years} years",
            key="lookback_years",
        )
        st.slider(
            "Risk-free rate (%)",
            min_value=0.0,
            max_value=20.0,
            step=0.1,
            key="risk_free_rate",
        )

    peer_pool = st.session_state["peer_pool"]
    if peer_pool:
        with st.spinner("Loading NAV history and calculating ratings..."):
            metrics_frame, histories, warnings = _build_rated_pool(
                peer_pool,
                int(st.session_state["lookback_years"]),
                float(st.session_state["risk_free_rate"]) / 100,
            )
    else:
        metrics_frame, histories, warnings = pd.DataFrame(), {}, []

    rated = rate_funds(metrics_frame, _current_weights())
    rated = apply_illiquidity_penalty(
        rated,
        st.session_state["regulatory_liquidity_metadata"],
        enabled=bool(st.session_state["regulatory_apply_penalty"]),
        threshold_days=float(st.session_state["regulatory_penalty_threshold"]),
        max_penalty=float(st.session_state["regulatory_penalty_max"]),
    )
    feed_state = "LIVE" if histories and not warnings else "PARTIAL" if histories else "UNAVAILABLE"
    st.session_state["feed_state"] = feed_state

    header_left, header_actions = st.columns([3, 2])
    with header_left:
        st.markdown(
            f"""
            <div class="hero-row">
              <div>
                <h1 class="hero-title"><span>QuantStar</span> // Institutional Quant Engine</h1>
                <p class="hero-subtitle">Custom Mutual Fund Rating Engine & Multi-Horizon Stock Screener</p>
              </div>
              <span class="status-pill"><span class="status-dot">●</span> MFAPI · {feed_state} NAV FEED</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with header_actions:
        reset_column, export_column = st.columns(2)
        reset_column.button(
            "Reset weights",
            key="reset_weights",
            on_click=_reset_weights,
            width="stretch",
            help="Restore the Balanced profile weights.",
        )
        export_column.download_button(
            "Export CSV",
            data=rated.to_csv(index=False).encode("utf-8"),
            file_name="quantstar_fund_ratings.csv",
            mime="text/csv",
            disabled=rated.empty,
            width="stretch",
        )

    for warning in warnings:
        st.warning(warning)

    ratings_tab, pool_tab, analytics_tab, simulator_tab, regulatory_tab, stock_tab = st.tabs(
        [
            "Live Ratings Leaderboard",
            "Manage Peer Pool & Search",
            "Visual Analytics",
            "Investor Simulators",
            "Portfolio & Regulatory Intelligence",
            "Multi-Horizon Stock Screener",
        ]
    )
    with ratings_tab:
        _render_leaderboard(rated, histories, _current_weights())
    with pool_tab:
        _render_search_and_pool()
    with analytics_tab:
        if rated.empty and not histories:
            st.info("Add funds with at least one year of history to view analytics.")
        else:
            if rated.empty:
                st.info("No fund has enough history for a rating; available NAV histories are shown below.")
            else:
                benchmark_source = st.selectbox(
                    "Benchmark",
                    options=["Nifty 50 (^NSEI)", "Category peer median"],
                    key="advanced_benchmark",
                    help="Choose the reference series for alpha, beta, and capture metrics. Peer median uses same-category funds in the active pool.",
                )
                analytics_rated = _enhance_with_advanced_metrics(
                    rated,
                    histories,
                    peer_pool,
                    float(st.session_state["risk_free_rate"]) / 100,
                    benchmark_source,
                )
                st.markdown('<p class="section-kicker">Relative positioning</p>', unsafe_allow_html=True)
                _render_efficiency_frontier(rated)
                st.markdown('<p class="section-kicker">Factor comparison</p>', unsafe_allow_html=True)
                _render_radar_chart(rated)
                st.markdown('<p class="section-kicker">Advanced benchmark metrics</p>', unsafe_allow_html=True)
                advanced = analytics_rated[[
                    "scheme_name",
                    "scheme_category",
                    "beta",
                    "jensens_alpha",
                    "rolling_beat_rate",
                    "high_consistency",
                    "upside_capture",
                    "downside_capture",
                    "recovery_days",
                    "ulcer_index",
                ]].copy()
                advanced = advanced.rename(columns={
                    "scheme_name": "Fund",
                    "scheme_category": "Category",
                    "beta": "Beta",
                    "jensens_alpha": "Jensen's Alpha (%)",
                    "rolling_beat_rate": "3Y Beat Rate (%)",
                    "high_consistency": "High-Consistency",
                    "upside_capture": "Upside Capture (%)",
                    "downside_capture": "Downside Capture (%)",
                    "recovery_days": "Recovery Days",
                    "ulcer_index": "Ulcer Index",
                })
                st.dataframe(
                    advanced,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "Jensen's Alpha (%)": st.column_config.NumberColumn(format="%.2f %%"),
                        "3Y Beat Rate (%)": st.column_config.NumberColumn(format="%.1f %%"),
                        "Upside Capture (%)": st.column_config.NumberColumn(format="%.1f %%"),
                        "Downside Capture (%)": st.column_config.NumberColumn(format="%.1f %%"),
                        "Recovery Days": st.column_config.NumberColumn(format="%.0f"),
                        "Ulcer Index": st.column_config.NumberColumn(format="%.2f"),
                        "High-Consistency": st.column_config.CheckboxColumn(),
                    },
                )
            st.markdown('<p class="section-kicker">Investment simulator</p>', unsafe_allow_html=True)
            _render_growth_chart(peer_pool, histories)
            st.markdown('<p class="section-kicker">Risk horizon</p>', unsafe_allow_html=True)
            _render_drawdown_chart(peer_pool, histories)
    with simulator_tab:
        _render_investor_simulators(
            peer_pool,
            _current_weights(),
            float(st.session_state["risk_free_rate"]) / 100,
        )
    with regulatory_tab:
        _render_regulatory_intelligence(
            peer_pool,
            rated,
            _current_weights(),
            float(st.session_state["risk_free_rate"]) / 100,
        )
    with stock_tab:
        _render_stock_screener()


@st.fragment
def _render_stock_screener() -> None:
    st.markdown('<p class="section-kicker">Multi-Horizon Equity Engine</p>', unsafe_allow_html=True)
    st.caption(
        "Institutional-grade stock screening across three orthogonal time horizons: "
        "Intraday (VWAP / EMA / RSI / RVOL), Short-Term Swing (MACD / 52W High Proximity), and "
        "Long-Term Compounders (ROE / Margin / Valuation / 200-SMA) with volatility-adjusted ATR stop-loss and profit targets."
    )

    ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([3, 1, 1])
    with ctrl_col1:
        default_tickers_str = ", ".join(st.session_state.get("stock_watchlist", DEFAULT_WATCHLIST))
        watchlist_input = st.text_input(
            "Watchlist Tickers (comma-separated)",
            value=default_tickers_str,
            key="screener_ticker_input",
            help="Enter NSE/BSE stock symbols. Suffix .NS is automatically added if omitted.",
        )
    with ctrl_col2:
        st.write("")
        st.write("")
        scan_btn = st.button("🔍 Scan Watchlist", key="screener_scan_btn", width="stretch")
    with ctrl_col3:
        st.write("")
        st.write("")
        reset_btn = st.button("↺ Reset Top 10", key="screener_reset_btn", width="stretch")

    if reset_btn:
        st.session_state["stock_watchlist"] = list(DEFAULT_WATCHLIST)
        st.session_state["scanned_stocks"] = []
        st.rerun()

    parsed_tickers = [format_ticker(t.strip()) for t in watchlist_input.split(",") if t.strip()]
    if parsed_tickers:
        st.session_state["stock_watchlist"] = parsed_tickers

    if scan_btn or not st.session_state.get("scanned_stocks"):
        with st.spinner("Analyzing multi-horizon technicals & fundamentals via live feed..."):
            st.session_state["scanned_stocks"] = analyze_watchlist(st.session_state["stock_watchlist"])

    scanned = st.session_state.get("scanned_stocks", [])
    if not scanned:
        st.info("Enter tickers above and click 'Scan Watchlist' to begin screening.")
        return

    # Macro KPI Summary Cards
    strong_buys = sum(
        1 for s in scanned
        if any(s[h]["rating"] == "Strong Buy" for h in ("intraday", "short_term", "long_term"))
    )
    buys = sum(
        1 for s in scanned
        if any(s[h]["rating"] == "Buy" for h in ("intraday", "short_term", "long_term"))
        and not any(s[h]["rating"] == "Strong Buy" for h in ("intraday", "short_term", "long_term"))
    )
    holds = sum(
        1 for s in scanned
        if all(s[h]["rating"] == "Hold" for h in ("intraday", "short_term", "long_term"))
    )
    cautions = len(scanned) - (strong_buys + buys + holds)

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    with kpi1:
        st.markdown(
            f"""<div class="stock-kpi-card"><div class="stock-kpi-title">Coverage Universe</div>
            <div class="stock-kpi-val" style="color:#F9FAFB">{len(scanned)} <span style="font-size:0.8rem;color:#9CA3AF">Stocks</span></div></div>""",
            unsafe_allow_html=True,
        )
    with kpi2:
        st.markdown(
            f"""<div class="stock-kpi-card"><div class="stock-kpi-title">High Conviction</div>
            <div class="stock-kpi-val" style="color:#10B981">{strong_buys} <span style="font-size:0.8rem;color:#6EE7B7">Strong Buy</span></div></div>""",
            unsafe_allow_html=True,
        )
    with kpi3:
        st.markdown(
            f"""<div class="stock-kpi-card"><div class="stock-kpi-title">Constructive / Buy</div>
            <div class="stock-kpi-val" style="color:#34D399">{buys} <span style="font-size:0.8rem;color:#A7F3D0">Buy</span></div></div>""",
            unsafe_allow_html=True,
        )
    with kpi4:
        st.markdown(
            f"""<div class="stock-kpi-card"><div class="stock-kpi-title">Neutral / Review</div>
            <div class="stock-kpi-val" style="color:#F59E0B">{holds + max(0, cautions)} <span style="font-size:0.8rem;color:#FCD34D">Hold / Review</span></div></div>""",
            unsafe_allow_html=True,
        )

    st.markdown('<p class="section-kicker" style="margin-top:20px">Multi-Horizon Screener Board</p>', unsafe_allow_html=True)

    table_rows = []
    for s in scanned:
        table_rows.append({
            "Ticker": s["ticker"],
            "Company": s["name"],
            "Sector": s["sector"],
            "Price (₹)": s["current_price"],
            "Intraday Score": s["intraday"]["score"],
            "Intraday Rating": s["intraday"]["rating"],
            "Intraday SL / Target": f"₹{s['intraday']['atr_stop_loss']:,.1f} / ₹{s['intraday']['atr_target']:,.1f}",
            "Swing Score": s["short_term"]["score"],
            "Swing Rating": s["short_term"]["rating"],
            "Swing SL / Target": f"₹{s['short_term']['atr_stop_loss']:,.1f} / ₹{s['short_term']['atr_target']:,.1f}",
            "Long-Term Score": s["long_term"]["score"],
            "Long-Term Rating": s["long_term"]["rating"],
        })
    df_screener = pd.DataFrame(table_rows)

    st.dataframe(
        df_screener,
        width="stretch",
        hide_index=True,
        column_config={
            "Ticker": st.column_config.TextColumn(width="small"),
            "Company": st.column_config.TextColumn(width="medium"),
            "Sector": st.column_config.TextColumn(width="medium"),
            "Price (₹)": st.column_config.NumberColumn(format="₹%.2f"),
            "Intraday Score": st.column_config.ProgressColumn(
                "Intraday Score", min_value=0, max_value=100, format="%.1f"
            ),
            "Intraday Rating": st.column_config.TextColumn(width="small"),
            "Swing Score": st.column_config.ProgressColumn(
                "Swing (1-12W)", min_value=0, max_value=100, format="%.1f"
            ),
            "Swing Rating": st.column_config.TextColumn(width="small"),
            "Long-Term Score": st.column_config.ProgressColumn(
                "Long-Term (3-5Y)", min_value=0, max_value=100, format="%.1f"
            ),
            "Long-Term Rating": st.column_config.TextColumn(width="small"),
        },
    )

    # Multi-Horizon Strategic Positioning Matrix (Plotly)
    st.markdown('<p class="section-kicker" style="margin-top:20px">Horizon Positioning Matrix</p>', unsafe_allow_html=True)
    matrix_fig = go.Figure()

    matrix_fig.add_shape(
        type="rect",
        x0=60, x1=100,
        y0=60, y1=100,
        fillcolor="rgba(16,185,129,0.12)",
        line={"width": 1, "color": "rgba(16,185,129,0.4)"},
        layer="below",
    )
    matrix_fig.add_annotation(
        x=80, y=95,
        text="Institutional Sweet Spot (Dual Momentum + Quality)",
        showarrow=False,
        font={"color": "#6EE7B7", "size": 11, "family": "Plus Jakarta Sans"},
    )

    tickers_list = [s["ticker"] for s in scanned]
    swing_scores = [s["short_term"]["score"] for s in scanned]
    lt_scores = [s["long_term"]["score"] for s in scanned]
    intraday_scores = [s["intraday"]["score"] for s in scanned]
    hover_texts = [
        f"<b>{s['ticker']}</b> - {s['name']}<br>"
        f"Current: ₹{s['current_price']:,.2f}<br>"
        f"Intraday: {s['intraday']['score']:.1f} ({s['intraday']['rating']})<br>"
        f"Swing: {s['short_term']['score']:.1f} ({s['short_term']['rating']})<br>"
        f"Long-Term: {s['long_term']['score']:.1f} ({s['long_term']['rating']})"
        for s in scanned
    ]

    matrix_fig.add_trace(
        go.Scatter(
            x=swing_scores,
            y=lt_scores,
            mode="markers+text",
            text=tickers_list,
            textposition="top center",
            customdata=hover_texts,
            hovertemplate="%{customdata}<extra></extra>",
            marker={
                "size": [14 + (sc / 100.0) * 12 for sc in intraday_scores],
                "color": swing_scores,
                "colorscale": [[0, "#F43F5E"], [0.4, "#F59E0B"], [0.65, "#34D399"], [1, "#10B981"]],
                "cmin": 20,
                "cmax": 90,
                "showscale": True,
                "colorbar": {"title": "Swing Score"},
                "line": {"color": "rgba(255,255,255,0.7)", "width": 1.5},
            },
        )
    )

    matrix_fig.add_vline(x=50, line_dash="dash", line_color="rgba(156,163,175,0.4)")
    matrix_fig.add_hline(y=50, line_dash="dash", line_color="rgba(156,163,175,0.4)")
    matrix_fig.update_layout(
        title="Multi-Horizon Positioning (Swing Momentum vs. Long-Term Compounder Quality)",
        xaxis={"title": "Short-Term Swing Score (1-12W) →", "range": [10, 100]},
        yaxis={"title": "Long-Term Quality Score (3-5Y+) →", "range": [10, 100]},
        height=480,
    )
    st.plotly_chart(apply_modern_plotly_theme(matrix_fig), width="stretch")

    # Deep-Dive Stock Inspector
    st.markdown('<p class="section-kicker" style="margin-top:20px">Deep-Dive Stock Inspector</p>', unsafe_allow_html=True)
    selected_ticker = st.selectbox(
        "Select Stock for Full Signal Decomposition",
        options=tickers_list,
        index=0 if tickers_list else 0,
        format_func=lambda t: f"{t} · {next((s['name'] for s in scanned if s['ticker'] == t), t)}",
        key="screener_selected_stock",
    )

    stock_detail = next((s for s in scanned if s["ticker"] == selected_ticker), None)
    if stock_detail:
        feed_badge = "LIVE FEED" if stock_detail.get("is_live_feed") else "SIMULATED CACHE"
        st.markdown(
            f"""
            <div style="display:flex;align-items:center;justify-content:space-between;padding:12px 18px;border-radius:12px;background:rgba(30,41,59,0.5);border:1px solid rgba(255,255,255,0.08);margin-bottom:16px">
              <div>
                <span style="font-size:1.25rem;font-weight:800;color:#F9FAFB">{html.escape(stock_detail['name'])}</span>
                <span style="color:#9CA3AF;font-size:0.85rem;margin-left:8px">({stock_detail['ticker']}) · {html.escape(stock_detail['sector'])}</span>
              </div>
              <div style="text-align:right">
                <span style="font-size:1.35rem;font-weight:800;color:#34D399">₹{stock_detail['current_price']:,.2f}</span>
                <span style="font-size:0.75rem;color:#9CA3AF;display:block">{feed_badge}</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        h_col1, h_col2, h_col3 = st.columns(3)

        # Intraday Card
        intra = stock_detail["intraday"]
        intra_rating_class = "rating-pill-strong-buy" if intra["rating"] == "Strong Buy" else ("rating-pill-buy" if intra["rating"] == "Buy" else ("rating-pill-hold" if intra["rating"] == "Hold" else "rating-pill-sell"))
        with h_col1:
            st.markdown(
                f"""
                <div class="glass-card" style="min-height:360px">
                  <div style="display:flex;justify-content:space-between;align-items:center">
                    <span style="font-size:0.75rem;font-weight:800;color:#22D3EE;letter-spacing:0.08em;text-transform:uppercase">1. Intraday Engine</span>
                    <span class="rating-pill {intra_rating_class}">{intra['rating']}</span>
                  </div>
                  <div class="score-line" style="margin:12px 0 8px">
                    <span class="score-value">{intra['score']:.1f}</span>
                    <span class="score-max">/ 100</span>
                  </div>
                  <p style="font-size:0.78rem;color:#CBD5E1;line-height:1.4;min-height:38px">{html.escape(intra['summary'])}</p>
                  <div style="padding:10px 0;border-top:1px solid rgba(255,255,255,0.08);margin-top:8px">
                    <div style="display:flex;justify-content:space-between;margin-bottom:6px">
                      <span style="font-size:0.75rem;color:#9CA3AF">ATR Stop-Loss</span>
                      <span style="font-size:0.78rem;font-weight:700;color:#FDA4AF">₹{intra['atr_stop_loss']:,.2f}</span>
                    </div>
                    <div style="display:flex;justify-content:space-between;margin-bottom:6px">
                      <span style="font-size:0.75rem;color:#9CA3AF">ATR Profit Target</span>
                      <span style="font-size:0.78rem;font-weight:700;color:#6EE7B7">₹{intra['atr_target']:,.2f}</span>
                    </div>
                  </div>
                  <div style="border-top:1px solid rgba(255,255,255,0.08);padding-top:10px">
                    <span class="section-kicker" style="font-size:0.62rem">Core Signals</span>
                    <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;margin-top:6px">
                      <div><span class="mini-label">SESSION VWAP</span><span class="mini-value">₹{intra['signals'].get('vwap', 0):,.1f}</span></div>
                      <div><span class="mini-label">VWAP SPREAD</span><span class="mini-value {'metric-pill-pos' if intra['signals'].get('price_vs_vwap_pct', 0) >= 0 else 'metric-pill-neg'}">{intra['signals'].get('price_vs_vwap_pct', 0):+.2f}%</span></div>
                      <div><span class="mini-label">5M RSI(14)</span><span class="mini-value">{intra['signals'].get('rsi_5m', 0):.1f}</span></div>
                      <div><span class="mini-label">RVOL (VOL/AVG)</span><span class="mini-value">{intra['signals'].get('rvol', 0):.2f}x</span></div>
                    </div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Swing Card
        swing = stock_detail["short_term"]
        swing_rating_class = "rating-pill-strong-buy" if swing["rating"] == "Strong Buy" else ("rating-pill-buy" if swing["rating"] == "Buy" else ("rating-pill-hold" if swing["rating"] == "Hold" else "rating-pill-sell"))
        with h_col2:
            st.markdown(
                f"""
                <div class="glass-card" style="min-height:360px">
                  <div style="display:flex;justify-content:space-between;align-items:center">
                    <span style="font-size:0.75rem;font-weight:800;color:#F59E0B;letter-spacing:0.08em;text-transform:uppercase">2. Short-Term Swing (1-12W)</span>
                    <span class="rating-pill {swing_rating_class}">{swing['rating']}</span>
                  </div>
                  <div class="score-line" style="margin:12px 0 8px">
                    <span class="score-value">{swing['score']:.1f}</span>
                    <span class="score-max">/ 100</span>
                  </div>
                  <p style="font-size:0.78rem;color:#CBD5E1;line-height:1.4;min-height:38px">{html.escape(swing['summary'])}</p>
                  <div style="padding:10px 0;border-top:1px solid rgba(255,255,255,0.08);margin-top:8px">
                    <div style="display:flex;justify-content:space-between;margin-bottom:6px">
                      <span style="font-size:0.75rem;color:#9CA3AF">Swing Stop-Loss</span>
                      <span style="font-size:0.78rem;font-weight:700;color:#FDA4AF">₹{swing['atr_stop_loss']:,.2f}</span>
                    </div>
                    <div style="display:flex;justify-content:space-between;margin-bottom:6px">
                      <span style="font-size:0.75rem;color:#9CA3AF">Swing Profit Target</span>
                      <span style="font-size:0.78rem;font-weight:700;color:#6EE7B7">₹{swing['atr_target']:,.2f}</span>
                    </div>
                  </div>
                  <div style="border-top:1px solid rgba(255,255,255,0.08);padding-top:10px">
                    <span class="section-kicker" style="font-size:0.62rem">Core Signals</span>
                    <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;margin-top:6px">
                      <div><span class="mini-label">EMA-21 / SMA-50</span><span class="mini-value">₹{swing['signals'].get('ema21_daily', 0):,.0f} / {swing['signals'].get('sma50_daily', 0):,.0f}</span></div>
                      <div><span class="mini-label">DAILY MACD HIST</span><span class="mini-value {'metric-pill-pos' if swing['signals'].get('macd_hist', 0) >= 0 else 'metric-pill-neg'}">{swing['signals'].get('macd_hist', 0):+.2f}</span></div>
                      <div><span class="mini-label">DAILY RSI(14)</span><span class="mini-value">{swing['signals'].get('rsi_daily', 0):.1f}</span></div>
                      <div><span class="mini-label">52W HIGH DIST</span><span class="mini-value">{swing['signals'].get('distance_52w_high_pct', 0):.1f}%</span></div>
                    </div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Long-Term Card
        lt = stock_detail["long_term"]
        lt_rating_class = "rating-pill-strong-buy" if lt["rating"] == "Strong Buy" else ("rating-pill-buy" if lt["rating"] == "Buy" else ("rating-pill-hold" if lt["rating"] == "Hold" else "rating-pill-sell"))
        with h_col3:
            st.markdown(
                f"""
                <div class="glass-card" style="min-height:360px">
                  <div style="display:flex;justify-content:space-between;align-items:center">
                    <span style="font-size:0.75rem;font-weight:800;color:#10B981;letter-spacing:0.08em;text-transform:uppercase">3. Long-Term (3-5Y+)</span>
                    <span class="rating-pill {lt_rating_class}">{lt['rating']}</span>
                  </div>
                  <div class="score-line" style="margin:12px 0 8px">
                    <span class="score-value">{lt['score']:.1f}</span>
                    <span class="score-max">/ 100</span>
                  </div>
                  <p style="font-size:0.78rem;color:#CBD5E1;line-height:1.4;min-height:38px">{html.escape(lt['summary'])}</p>
                  <div style="padding:10px 0;border-top:1px solid rgba(255,255,255,0.08);margin-top:8px">
                    <div style="display:flex;justify-content:space-between;margin-bottom:6px">
                      <span style="font-size:0.75rem;color:#9CA3AF">Key Support (200-SMA)</span>
                      <span style="font-size:0.78rem;font-weight:700;color:#FDA4AF">₹{lt['atr_stop_loss']:,.2f}</span>
                    </div>
                    <div style="display:flex;justify-content:space-between;margin-bottom:6px">
                      <span style="font-size:0.75rem;color:#9CA3AF">3-Year Intrinsic Target</span>
                      <span style="font-size:0.78rem;font-weight:700;color:#6EE7B7">₹{lt['atr_target']:,.2f}</span>
                    </div>
                  </div>
                  <div style="border-top:1px solid rgba(255,255,255,0.08);padding-top:10px">
                    <span class="section-kicker" style="font-size:0.62rem">Fundamentals & Trend</span>
                    <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;margin-top:6px">
                      <div><span class="mini-label">ROE / NET MARGIN</span><span class="mini-value">{lt['signals'].get('roe', 0):.1f}% / {lt['signals'].get('profit_margin', 0):.1f}%</span></div>
                      <div><span class="mini-label">P/E & P/B RATIO</span><span class="mini-value">{lt['signals'].get('pe_ratio', 0):.1f}x / {lt['signals'].get('pb_ratio', 0):.1f}x</span></div>
                      <div><span class="mini-label">DEBT / EQUITY</span><span class="mini-value">{lt['signals'].get('debt_to_equity', 0):.1f}%</span></div>
                      <div><span class="mini-label">200-SMA SPREAD</span><span class="mini-value {'metric-pill-pos' if lt['signals'].get('price_vs_sma200_pct', 0) >= 0 else 'metric-pill-neg'}">{lt['signals'].get('price_vs_sma200_pct', 0):+.1f}%</span></div>
                    </div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def main() -> None:
    _initialize_session()
    _inject_styles()
    _dashboard_fragment()


if __name__ == "__main__":
    main()