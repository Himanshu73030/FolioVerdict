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
from quant_engine import SCORE_COLUMNS, calculate_fund_metrics, normalize_weights, rate_funds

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
        if "lines" in (trace.mode or ""):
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
                "expense_ratio": float(fund["expense_ratio"]),
                "years_available": years_available,
            }
        )
        fund_metrics.append(metrics)

    return pd.DataFrame(fund_metrics), histories, warnings


def _render_leaderboard(rated: pd.DataFrame) -> None:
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


@st.fragment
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
    feed_state = "LIVE" if histories and not warnings else "PARTIAL" if histories else "UNAVAILABLE"
    st.session_state["feed_state"] = feed_state

    header_left, header_actions = st.columns([3, 2])
    with header_left:
        st.markdown(
            f"""
            <div class="hero-row">
              <div>
                <h1 class="hero-title"><span>QuantStar</span> // Dynamic MF Rating Engine</h1>
                <p class="hero-subtitle">Peer-relative performance, risk, and cost analysis</p>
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

    ratings_tab, pool_tab, analytics_tab = st.tabs(
        ["Live Ratings Leaderboard", "Manage Peer Pool & Search", "Visual Analytics"]
    )
    with ratings_tab:
        _render_leaderboard(rated)
    with pool_tab:
        _render_search_and_pool()
    with analytics_tab:
        if rated.empty and not histories:
            st.info("Add funds with at least one year of history to view analytics.")
        else:
            if rated.empty:
                st.info("No fund has enough history for a rating; available NAV histories are shown below.")
            else:
                st.markdown('<p class="section-kicker">Relative positioning</p>', unsafe_allow_html=True)
                _render_efficiency_frontier(rated)
                st.markdown('<p class="section-kicker">Factor comparison</p>', unsafe_allow_html=True)
                _render_radar_chart(rated)
            st.markdown('<p class="section-kicker">Investment simulator</p>', unsafe_allow_html=True)
            _render_growth_chart(peer_pool, histories)
            st.markdown('<p class="section-kicker">Risk horizon</p>', unsafe_allow_html=True)
            _render_drawdown_chart(peer_pool, histories)


def main() -> None:
    _initialize_session()
    _inject_styles()
    _dashboard_fragment()


if __name__ == "__main__":
    main()