"""Streamlit dashboard for peer-relative Indian mutual fund ratings and multi-horizon stock screener."""

from __future__ import annotations

import html
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

st.set_page_config(page_title="FolioVerdict · Institutional Financial Verdict Platform", page_icon=":material/candlestick_chart:", layout="wide")

from icons import render_icon, render_star_svgs
from data_fetcher import (
    fetch_scheme_history,
    fetch_schemes_parallel,
    get_default_peer_group,
    search_schemes,
)
from quant_engine import (
    SCORE_COLUMNS,
    calculate_capture_ratios,
    calculate_drawdown_recovery,
    calculate_fund_metrics,
    calculate_jensen_alpha_beta,
    calculate_rolling_beat_rate,
    calculate_ulcer_index,
    downsample_series,
    normalize_weights,
    rate_funds,
)

DEFAULT_WATCHLIST = [
    "RELIANCE.NS",
    "TCS.NS",
    "HDFCBANK.NS",
    "INFY.NS",
    "ICICIBANK.NS",
    "BHARTIARTL.NS",
    "LT.NS",
    "SUNPHARMA.NS",
    "TATAMOTORS.NS",
    "BAJFINANCE.NS",
]

PLOTLY_CONFIG = {
    "displayModeBar": False,
    "staticPlot": False,
    "responsive": True,
}


def has_valid_candlestick_columns(frame: pd.DataFrame) -> bool:
    """Return whether a frame can safely render the required OHLC candlestick columns."""
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        return False
    required = ("Open", "High", "Low", "Close")
    if not all(column in frame.columns for column in required):
        return False
    numeric = frame[list(required)].apply(pd.to_numeric, errors="coerce")
    numeric = numeric.replace([np.inf, -np.inf], np.nan)
    return bool(numeric.notna().all(axis=None)) and len(numeric) > 0


NAV_WORKSPACES = [
    ":material/leaderboard: Ratings",
    ":material/science: Simulate",
    ":material/verified_user: Risk",
    ":material/candlestick_chart: Stocks",
    ":material/diamond: Metals",
    ":material/account_balance_wallet: Portfolio",
    ":material/tune: Pool",
]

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
RISK_PROFILE_LABELS = {
    "Conservative": "Safe",
    "Balanced": "Balanced",
    "Aggressive": "Growth",
    "Custom": "Custom",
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
    st.session_state.setdefault("regulatory_liquidity_metadata", None)
    st.session_state.setdefault("regulatory_holdings", None)
    st.session_state.setdefault("audited_raw_holdings", None)
    st.session_state.setdefault("portfolio_audit_res", None)
    if "stock_watchlist" not in st.session_state:
        st.session_state["stock_watchlist"] = list(DEFAULT_WATCHLIST)
    if "scanned_stocks" not in st.session_state:
        st.session_state["scanned_stocks"] = []
    if "selected_screener_ticker" not in st.session_state:
        st.session_state["selected_screener_ticker"] = DEFAULT_WATCHLIST[0]
    st.session_state.setdefault("stocks_sub_view_toggle", "Deep-Dive & Watchlist")
    st.session_state.setdefault("opportunity_investment_term", "Medium-Term")
    st.session_state.setdefault("opportunity_cap_filter", "All Caps")
    st.session_state.setdefault("opportunity_scan_scope", "Curated All-Cap (Fast · 90 Stocks)")
    st.session_state.setdefault("opportunity_chart_mode", ":material/candlestick_chart: Pattern & Risk Candlestick")
    st.session_state.setdefault("opportunity_results", pd.DataFrame())
    st.session_state.setdefault("opportunity_scan_filters", {})
    st.session_state.setdefault("opportunity_scan_error", None)
    st.session_state.setdefault("opportunity_selected_ticker", None)
    if "last_active_workspace" not in st.session_state:
        st.session_state["last_active_workspace"] = NAV_WORKSPACES[0]


def _guard_workspace_nav() -> None:
    if st.session_state.get("active_workspace_nav") is None:
        st.session_state["active_workspace_nav"] = st.session_state.get(
            "last_active_workspace", NAV_WORKSPACES[0]
        )


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
        :root {
            color-scheme: dark;
            --ink: #f3f4f6;
            --ink-secondary: #d1d5db;
            --muted: #9ca3af;
            --bg-obsidian: #090b0f;
            --bg-sidebar: #0c0f15;
            --surface: rgba(17, 20, 27, 0.94);
            --surface-card: #11141b;
            --surface-elevated: #171b24;
            --line: rgba(255, 255, 255, 0.08);
            --line-strong: rgba(255, 255, 255, 0.16);
            --line-gold: rgba(212, 168, 83, 0.28);
            --brand-gold: #d4a853;
            --brand-gold-bright: #e6c378;
            --brand-gold-dim: rgba(212, 168, 83, 0.14);
            --brand-emerald: #34d399;
            --brand-blue: #60a5fa;
            --brand-amber: #fbbf24;
            --brand-rose: #fb7185;
            --ease-out-quint: cubic-bezier(0.22, 1, 0.36, 1);
        }
        html {
            color-scheme: dark;
        }
        html, body, [class*="css"], [data-testid="stMarkdownContainer"] {
            font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        }
        .tabular-nums, .mini-value, .score-value, .stock-kpi-val, .summary-main, [data-testid="stDataFrame"], [data-testid="stMetricValue"] {
            font-variant-numeric: tabular-nums;
        }
        [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"]:has(style) {
            display: none !important;
            margin: 0 !important;
            padding: 0 !important;
        }
        [data-testid="stMainBlockContainer"],
        [data-testid="stAppViewContainer"] [data-testid="stMainBlockContainer"],
        [data-testid="stAppViewContainer"] > section[data-testid="stMain"] [data-testid="stMainBlockContainer"],
        .block-container {
            padding-top: 0 !important;
            padding-bottom: 2rem !important;
            padding-left: 2rem !important;
            padding-right: 2rem !important;
            max-width: 100% !important;
        }
        [data-testid="stAppViewContainer"] { background: #090b0f; }
        [data-testid="stSidebar"] { background: #0c0f15; border-right: 1px solid rgba(255, 255, 255, 0.07); }
        section[data-testid="stSidebar"][data-collapsed="false"],
        section[data-testid="stSidebar"][aria-expanded="true"] {
            width: 305px !important;
            min-width: 305px !important;
            max-width: 305px !important;
        }
        section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
            padding-left: 1rem !important;
            padding-right: 1rem !important;
        }

        /* --- Clean Top Chrome (Keep Sidebar Toggle Clickable) --- */
        [data-testid="stAppDeployButton"],
        [data-testid="stDeployButton"],
        .stAppDeployButton,
        [data-testid="stToolbarActions"],
        [data-testid="stDecoration"],
        [data-testid="stStatusWidget"],
        [data-testid="stMainMenu"],
        #MainMenu,
        footer {
            display: none !important;
            visibility: hidden !important;
        }
        header[data-testid="stHeader"] {
            background: transparent !important;
            height: 0 !important;
            min-height: 0 !important;
            overflow: visible !important;
            pointer-events: none !important;
            z-index: 1001 !important;
        }
        [data-testid="stToolbar"] {
            background: transparent !important;
            height: 0 !important;
            min-height: 0 !important;
            padding: 0 !important;
            overflow: visible !important;
            pointer-events: none !important;
        }
        [data-testid="stExpandSidebarButton"],
        [data-testid="collapsedControl"] {
            position: fixed !important;
            top: 9px !important;
            left: 12px !important;
            height: 36px !important;
            min-height: 36px !important;
            width: 36px !important;
            display: inline-flex !important;
            align-items: center !important;
            justify-content: center !important;
            padding: 0 !important;
            z-index: 1002 !important;
            pointer-events: auto !important;
        }
        [data-testid="stSidebarCollapseButton"] {
            pointer-events: auto !important;
        }

        /* --- True Edge-to-Edge Sticky Command Navbar --- */
        .st-key-fv_top_header {
            position: sticky !important;
            top: 0 !important;
            z-index: 999 !important;
            display: flex !important;
            align-items: center !important;
            min-height: 54px !important;
            box-sizing: border-box !important;
            max-width: none !important;
            margin: 0 -2rem 1.25rem -2rem !important;
            width: calc(100% + 4rem) !important;
            padding: 0.45rem 1rem 0.45rem 3.25rem !important;
            background: rgba(9, 11, 15, 0.96) !important;
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            border: none !important;
            border-radius: 0 !important;
            border-bottom: 1px solid rgba(212, 168, 83, 0.18) !important;
            box-shadow: 0 6px 24px rgba(0, 0, 0, 0.48) !important;
        }
        /* Reclaim left padding when sidebar is open (data-collapsed="false" in Streamlit 1.66+) */
        [data-testid="stAppViewContainer"]:has([data-testid="stSidebar"][data-collapsed="false"]) .st-key-fv_top_header,
        [data-testid="stAppViewContainer"]:has(section[data-testid="stSidebar"][aria-expanded="true"]) .st-key-fv_top_header {
            padding-left: 0.85rem !important;
            padding-right: 0.85rem !important;
        }
        /* Outer 3-Zone Flex Bar: Auto | 1fr (bounded/scrollable) | Auto */
        .st-key-fv_top_header [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"]:nth-child(3)) {
            display: flex !important;
            flex-wrap: nowrap !important;
            align-items: center !important;
            gap: 0.5rem !important;
            width: 100% !important;
        }
        .st-key-fv_top_header [data-testid="stColumn"] {
            display: flex !important;
            align-items: center !important;
        }
        .st-key-fv_top_header [data-testid="stColumn"] > div,
        .st-key-fv_top_header [data-testid="stColumn"] [data-testid="stVerticalBlock"],
        .st-key-fv_top_header [data-testid="stColumn"] [data-testid="stElementContainer"],
        .st-key-fv_top_header [data-testid="stMarkdown"],
        .st-key-fv_top_header [data-testid="stMarkdownContainer"] {
            display: flex !important;
            align-items: center !important;
            margin-top: 0 !important;
            margin-bottom: 0 !important;
            padding-top: 0 !important;
            padding-bottom: 0 !important;
            gap: 0 !important;
        }
        .st-key-fv_top_header [data-testid="stMarkdownContainer"] p {
            margin: 0 !important;
            line-height: 1 !important;
        }
        .st-key-fv_top_header [data-testid="stWidgetLabel"] {
            display: none !important;
        }
        .st-key-fv_top_header svg {
            display: block !important;
        }
        .fv-live-dot {
            box-shadow: 0 0 6px rgba(52, 211, 153, 0.55);
            animation: fvPulse 2.4s infinite ease-in-out;
            will-change: transform, opacity;
        }
        /* Zone 1: Brand Lockup — never shrink or get overlapped */
        .st-key-fv_top_header [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(1) {
            flex: 0 0 auto !important;
            width: auto !important;
            min-width: max-content !important;
            max-width: max-content !important;
        }
        /* Zone 2: Center Pill Rail — left-anchored fallback with margin-inline:auto safe centering */
        .st-key-fv_top_header [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(2) {
            flex: 1 1 0% !important;
            width: auto !important;
            min-width: 0 !important;
            overflow: hidden !important;
            justify-content: flex-start !important;
        }
        .st-key-fv_top_header [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(2) > div,
        .st-key-fv_top_header [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(2) [data-testid="stVerticalBlock"],
        .st-key-fv_top_header [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(2) [data-testid="stElementContainer"] {
            width: 100% !important;
            max-width: 100% !important;
            min-width: 0 !important;
            justify-content: flex-start !important;
            overflow: hidden !important;
        }
        .st-key-fv_top_header [data-testid="stButtonGroup"],
        .st-key-fv_top_header [data-testid="stSegmentedControl"] {
            display: flex !important;
            justify-content: flex-start !important;
            align-items: center !important;
            width: max-content !important;
            max-width: 100% !important;
            min-width: 0 !important;
            margin-left: auto !important;
            margin-right: auto !important;
            overflow: hidden !important;
        }
        .st-key-fv_top_header [data-testid="stButtonGroup"] > div:not([data-testid="stWidgetLabel"]),
        .st-key-fv_top_header [data-testid="stButtonGroup"] [role="radiogroup"],
        .st-key-fv_top_header [data-baseweb="button-group"] {
            display: flex !important;
            flex-wrap: nowrap !important;
            align-items: center !important;
            justify-content: flex-start !important;
            width: max-content !important;
            max-width: 100% !important;
            min-height: 34px !important;
            height: 36px !important;
            margin-left: auto !important;
            margin-right: auto !important;
            overflow-x: auto !important;
            overflow-y: hidden !important;
            scrollbar-width: none !important;
            -ms-overflow-style: none !important;
            padding: 0 !important;
            margin-block: 0 !important;
            gap: 0 !important;
            -webkit-mask-image: none !important;
            mask-image: none !important;
        }
        .st-key-fv_top_header [data-testid="stButtonGroup"]::-webkit-scrollbar,
        .st-key-fv_top_header [data-testid="stButtonGroup"] > div::-webkit-scrollbar,
        .st-key-fv_top_header [data-testid="stButtonGroup"] [role="radiogroup"]::-webkit-scrollbar,
        .st-key-fv_top_header [data-baseweb="button-group"]::-webkit-scrollbar {
            display: none !important;
        }
        .st-key-fv_top_header [data-testid="stButtonGroup"] button,
        .st-key-fv_top_header [data-baseweb="button-group"] button {
            padding: 0.25rem 0.48rem !important;
            min-height: 34px !important;
            height: 34px !important;
            font-size: 12px !important;
            gap: 0.25rem !important;
            white-space: nowrap !important;
            display: inline-flex !important;
            align-items: center !important;
            justify-content: center !important;
            flex-shrink: 0 !important;
            min-width: auto !important;
        }
        .st-key-fv_top_header [data-testid="stButtonGroup"] button p,
        .st-key-fv_top_header [data-baseweb="button-group"] button p {
            font-size: 12px !important;
            margin: 0 !important;
            line-height: 1 !important;
        }
        .st-key-fv_top_header [data-testid="stButtonGroup"] button [data-testid="stIconMaterial"],
        .st-key-fv_top_header [data-testid="stButtonGroup"] button span[translate="no"],
        .st-key-fv_top_header [data-baseweb="button-group"] button span[translate="no"] {
            font-size: 15px !important;
        }
        .st-key-fv_top_header [data-testid="stButtonGroup"] button[data-selected]:not([data-disabled]),
        .st-key-fv_top_header [data-testid="stButtonGroup"] button[aria-checked="true"],
        .st-key-fv_top_header [data-baseweb="button-group"] button[data-selected]:not([data-disabled]) {
            background: linear-gradient(135deg, rgba(212, 168, 83, 0.22), #171b24) !important;
            color: #e6c378 !important;
            border-color: #d4a853 !important;
        }
        /* Zone 3: Right PDF & Refresh Actions — fixed natural width, pinned right */
        .st-key-fv_top_header [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(3) {
            flex: 0 0 auto !important;
            width: auto !important;
            min-width: max-content !important;
            max-width: max-content !important;
            margin-left: auto !important;
            justify-content: flex-end !important;
        }
        .st-key-fv_header_actions {
            display: flex !important;
            flex-wrap: nowrap !important;
            align-items: center !important;
            justify-content: flex-end !important;
            gap: 0.35rem !important;
            width: auto !important;
            min-width: max-content !important;
        }
        .st-key-fv_header_actions > [data-testid="stElementContainer"] {
            flex: 0 0 auto !important;
            width: auto !important;
            min-width: max-content !important;
        }
        .st-key-fv_top_header [data-testid="stButton"],
        .st-key-fv_top_header [data-testid="stPopover"] {
            display: inline-flex !important;
            align-items: center !important;
            justify-content: flex-end !important;
            width: auto !important;
        }
        .st-key-fv_top_header [data-testid="stButton"] button,
        .st-key-fv_top_header [data-testid="stPopover"] button {
            min-height: 34px !important;
            height: 34px !important;
            width: auto !important;
            min-width: 34px !important;
            padding: 0.25rem 0.45rem !important;
            border-radius: 9px !important;
            background: rgba(17, 20, 27, 0.85) !important;
            border: 1px solid rgba(255, 255, 255, 0.10) !important;
            display: inline-flex !important;
            align-items: center !important;
            justify-content: center !important;
            white-space: nowrap !important;
        }
        .st-key-fv_top_header [data-testid="stButton"] button:hover,
        .st-key-fv_top_header [data-testid="stPopover"] button:hover {
            border-color: rgba(212, 168, 83, 0.50) !important;
            background: rgba(212, 168, 83, 0.12) !important;
        }
        @media (max-width: 1180px) {
            .st-key-fv_top_header .fv-brand-text {
                display: none !important;
            }
            .st-key-fv_top_header [data-testid="stButtonGroup"] button,
            .st-key-fv_top_header [data-baseweb="button-group"] button {
                padding: 0.2rem 0.35rem !important;
            }
        }

        /* --- Sidebar Single-Row Risk Profile Strip --- */
        section[data-testid="stSidebar"] [data-testid="stButtonGroup"] [role="radiogroup"],
        section[data-testid="stSidebar"] [data-baseweb="button-group"] {
            display: flex !important;
            flex-wrap: nowrap !important;
            width: 100% !important;
            gap: 0 !important;
            overflow: visible !important;
        }
        section[data-testid="stSidebar"] [data-testid="stButtonGroup"] button,
        section[data-testid="stSidebar"] [data-baseweb="button-group"] button {
            flex: 1 1 auto !important;
            min-width: fit-content !important;
            padding: 0.3rem 0.4rem !important;
            min-height: 34px !important;
            height: 34px !important;
            white-space: nowrap !important;
            justify-content: center !important;
            border-radius: 0 !important;
            border-width: 1px !important;
            margin-right: -1px !important;
        }
        section[data-testid="stSidebar"] [data-testid="stButtonGroup"] button:first-of-type,
        section[data-testid="stSidebar"] [data-baseweb="button-group"] button:first-of-type {
            border-radius: 8px 0 0 8px !important;
        }
        section[data-testid="stSidebar"] [data-testid="stButtonGroup"] button:last-of-type,
        section[data-testid="stSidebar"] [data-baseweb="button-group"] button:last-of-type {
            border-radius: 0 8px 8px 0 !important;
            margin-right: 0 !important;
        }
        section[data-testid="stSidebar"] [data-testid="stButtonGroup"] button[data-selected]:not([data-disabled]),
        section[data-testid="stSidebar"] [data-testid="stButtonGroup"] button[aria-checked="true"],
        section[data-testid="stSidebar"] [data-baseweb="button-group"] button[data-selected]:not([data-disabled]) {
            background: linear-gradient(135deg, rgba(212, 168, 83, 0.22), #171b24) !important;
            color: #e6c378 !important;
            border-color: #d4a853 !important;
            z-index: 2 !important;
        }
        section[data-testid="stSidebar"] [data-testid="stButtonGroup"] button div,
        section[data-testid="stSidebar"] [data-testid="stButtonGroup"] button p,
        section[data-testid="stSidebar"] [data-baseweb="button-group"] button div,
        section[data-testid="stSidebar"] [data-baseweb="button-group"] button p {
            font-size: 12px !important;
            margin: 0 !important;
            line-height: 1 !important;
            overflow: visible !important;
            text-overflow: clip !important;
        }

        /* --- 60fps GPU-Composited Keyframe Animations (transform & opacity only) --- */
        @keyframes fvViewEnter {
            0% { opacity: 0; transform: translateY(6px); }
            100% { opacity: 1; transform: translateY(0); }
        }
        @keyframes fvCardRise {
            0% { opacity: 0; transform: translateY(8px); }
            100% { opacity: 1; transform: translateY(0); }
        }
        @keyframes fvScaleX {
            0% { transform: scaleX(0); }
            100% { transform: scaleX(1); }
        }
        @keyframes fvPulse {
            0%, 100% { transform: scale(1); opacity: 1; }
            50% { transform: scale(1.22); opacity: 0.65; }
        }
        @keyframes fvSkeletonOpacity {
            0%, 100% { opacity: 0.38; }
            50% { opacity: 0.85; }
        }

        .fv-view-enter {
            animation: fvViewEnter 220ms var(--ease-out-quint) both;
            will-change: transform, opacity;
        }
        .fv-card-stagger-1 {
            animation: fvCardRise 260ms var(--ease-out-quint) 0ms both;
            will-change: transform, opacity;
        }
        .fv-card-stagger-2 {
            animation: fvCardRise 260ms var(--ease-out-quint) 40ms both;
            will-change: transform, opacity;
        }
        .fv-card-stagger-3 {
            animation: fvCardRise 260ms var(--ease-out-quint) 80ms both;
            will-change: transform, opacity;
        }
        .fv-card-stagger-4 {
            animation: fvCardRise 260ms var(--ease-out-quint) 120ms both;
            will-change: transform, opacity;
        }

        /* --- Editorial Workspace Header & Typographic Scale --- */
        .status-pill {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            border: 1px solid rgba(212, 168, 83, 0.30);
            background: rgba(212, 168, 83, 0.10);
            border-radius: 999px;
            padding: 3px 10px;
            color: #e6c378;
            font-size: 0.72rem;
            font-weight: 700;
        }
        .workspace-header {
            position: relative;
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 6px 0 14px;
            margin-bottom: 18px;
            border-bottom: 1px solid var(--line);
        }
        .workspace-header::after {
            content: "";
            position: absolute;
            left: 0;
            bottom: -1px;
            width: 52px;
            height: 2px;
            background: #d4a853;
        }
        .workspace-title {
            font-size: 1.4rem;
            font-weight: 700;
            letter-spacing: -0.025em;
            color: #f3f4f6;
            margin: 0;
            line-height: 1.24;
        }
        .workspace-subtitle {
            font-size: 0.825rem;
            font-weight: 500;
            color: #9ca3af;
            margin: 4px 0 0;
            line-height: 1.45;
            max-width: 78ch;
        }
        .section-title {
            font-size: 0.78rem;
            font-weight: 600;
            color: #d1d5db;
            margin: 10px 0 6px;
            letter-spacing: -0.01em;
        }
        .section-title-clean {
            font-size: 1rem;
            font-weight: 600;
            color: #e5e7eb;
            margin: 0;
            letter-spacing: -0.01em;
        }
        .section-kicker {
            color: #d4a853;
            font-size: 0.68rem;
            font-weight: 700;
            letter-spacing: 0.10em;
            text-transform: uppercase;
            margin: 0 0 8px;
        }

        /* --- Interactive Navigation Pills --- */
        div[data-testid="stSegmentedControl"] [data-baseweb="button-group"] {
            background: rgba(17, 20, 27, 0.85);
            border: 1px solid var(--line);
            border-radius: 999px;
            padding: 3px;
            gap: 3px;
            flex-wrap: nowrap !important;
            overflow-x: auto;
            scrollbar-width: none;
            -ms-overflow-style: none;
        }
        div[data-testid="stSegmentedControl"] [data-baseweb="button-group"]::-webkit-scrollbar {
            display: none;
        }
        div[data-testid="stSegmentedControl"] button {
            border-radius: 999px !important;
            border: 1px solid transparent !important;
            background: transparent !important;
            color: #9ca3af !important;
            font-weight: 600 !important;
            font-size: 0.79rem !important;
            padding: 5px 11px !important;
            min-height: 36px !important;
            white-space: nowrap !important;
            flex-shrink: 0 !important;
            transition: background-color 180ms ease, color 180ms ease, border-color 180ms ease, transform 120ms ease !important;
            will-change: transform;
        }
        div[data-testid="stSegmentedControl"] button:hover {
            color: #f3f4f6 !important;
            transform: translateY(-1px);
        }
        div[data-testid="stSegmentedControl"] button:active {
            transform: scale(0.97) !important;
        }
        div[data-testid="stSegmentedControl"] button[aria-checked="true"],
        div[data-testid="stSegmentedControl"] button[data-checked="true"] {
            background: linear-gradient(135deg, rgba(212, 168, 83, 0.22), #171b24) !important;
            color: #e6c378 !important;
            border: 1px solid #d4a853 !important;
        }

        /* --- Native Material Icon Styling --- */
        div[data-testid="stSegmentedControl"] button span[data-testid="stIconMaterial"],
        div[data-testid="stSegmentedControl"] button [class*="material-symbols"],
        button span[data-testid="stIconMaterial"],
        button [class*="material-symbols"] {
            opacity: 0.85;
            font-size: 1.05rem !important;
            vertical-align: middle;
            transition: opacity 160ms ease, color 160ms ease;
        }
        div[data-testid="stSegmentedControl"] button[aria-checked="true"] span[data-testid="stIconMaterial"],
        div[data-testid="stSegmentedControl"] button[aria-checked="true"] [class*="material-symbols"],
        div[data-testid="stSegmentedControl"] button[data-checked="true"] span[data-testid="stIconMaterial"],
        div[data-testid="stSegmentedControl"] button[data-checked="true"] [class*="material-symbols"] {
            opacity: 1.0;
            color: #d4a853 !important;
        }

        /* --- Institutional SVG Icon Badges --- */
        .fv-icon, .qs-icon {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            vertical-align: middle;
            line-height: 1;
        }
        .fv-icon-badge {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            background: rgba(212, 168, 83, 0.12);
            border: 1px solid rgba(212, 168, 83, 0.28);
            border-radius: 8px;
            padding: 5px;
            line-height: 1;
            vertical-align: middle;
        }
        .fv-icon-badge.emerald {
            background: rgba(52, 211, 153, 0.12);
            border-color: rgba(52, 211, 153, 0.26);
        }
        .fv-icon-badge.blue {
            background: rgba(96, 165, 250, 0.12);
            border-color: rgba(96, 165, 250, 0.26);
        }
        .fv-icon-badge.amber {
            background: rgba(212, 168, 83, 0.14);
            border-color: rgba(212, 168, 83, 0.30);
        }
        .fv-icon-badge.rose {
            background: rgba(251, 113, 133, 0.12);
            border-color: rgba(251, 113, 133, 0.26);
        }
        .fv-icon-badge.slate {
            background: rgba(156, 163, 175, 0.10);
            border-color: rgba(156, 163, 175, 0.20);
        }
        .fv-star-group, .qs-star-group {
            display: inline-flex;
            align-items: center;
            gap: 2px;
            vertical-align: middle;
        }

        /* --- Tactile Obsidian Cards & Micro-Interactions --- */
        .glass-card {
            height: 100%;
            min-height: 200px;
            padding: 16px;
            border-radius: 12px;
            border: 1px solid var(--line);
            background: var(--surface);
            box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.03);
            transition: transform 180ms var(--ease-out-quint), border-color 180ms ease, box-shadow 180ms ease;
            will-change: transform;
        }
        .glass-card:hover {
            transform: translateY(-2px);
            border-color: rgba(212, 168, 83, 0.42);
            box-shadow: 0 10px 26px -8px rgba(0, 0, 0, 0.55), 0 0 0 1px rgba(212, 168, 83, 0.12);
        }
        .podium-card.rank-1 {
            border-top: 2px solid #d4a853;
            background: linear-gradient(180deg, rgba(212, 168, 83, 0.06) 0%, rgba(17, 20, 27, 0.96) 48%);
        }
        .podium-card.rank-2 { border-top: 2px solid #cbd5e1; }
        .podium-card.rank-3 { border-top: 2px solid #b87333; }
        .podium-top { display: flex; align-items: center; justify-content: space-between; }
        .rank-medal { color: #d4a853; font-size: 0.72rem; font-weight: 800; letter-spacing: 0.04em; }
        .star-badge {
            border-radius: 999px;
            padding: 3px 8px;
            color: #090b0f;
            background: linear-gradient(110deg, #d4a853, #e6c378);
            font-size: 0.75rem;
            font-weight: 800;
        }
        .fund-title {
            margin: 12px 0 6px;
            min-height: 38px;
            color: var(--ink);
            font-size: 0.92rem;
            font-weight: 700;
            line-height: 1.35;
        }
        .score-line { display: flex; align-items: baseline; gap: 6px; margin: 6px 0 4px; }
        .score-value { color: #f3f4f6; font-size: 1.8rem; font-weight: 800; line-height: 1; }
        .score-max { color: #9ca3af; font-size: 0.8rem; font-weight: 600; }
        .score-bar-track {
            height: 4px;
            background: rgba(255, 255, 255, 0.08);
            border-radius: 999px;
            overflow: hidden;
            margin: 4px 0 10px;
        }
        .score-bar-fill {
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, #a67c2e 0%, #d4a853 55%, #e6c378 100%);
            transform-origin: left center;
            animation: fvScaleX 420ms var(--ease-out-quint) both;
            will-change: transform;
        }
        .card-metrics {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 8px;
            border-top: 1px solid var(--line);
            padding-top: 10px;
        }
        .mini-label { display: block; color: #9ca3af; font-size: 0.62rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; }
        .mini-value { display: block; margin-top: 2px; font-size: 0.78rem; font-weight: 700; }

        /* Semantic metric colors with high contrast (>= 4.5:1) */
        .metric-pill-pos { color: #34d399 !important; font-weight: 700; }
        .metric-pill-neg { color: #fda4af !important; font-weight: 700; }
        .metric-pill-neutral { color: #d1d5db !important; font-weight: 600; }
        .metric-pill-gold { color: #e6c378 !important; font-weight: 700; }
        .metric-pill-amber { color: #fcd34d !important; font-weight: 700; }
        .metric-pill-blue { color: #60a5fa !important; font-weight: 700; }
        .metric-pill-cyan { color: #60a5fa !important; font-weight: 700; }

        .rating-pill { border-radius: 999px; padding: 2px 8px; font-size: 0.72rem; font-weight: 700; }
        .rating-pill-strong-buy { background: rgba(52, 211, 153, 0.16); border: 1px solid #34d399; color: #34d399; }
        .rating-pill-buy { background: rgba(52, 211, 153, 0.10); border: 1px solid rgba(52, 211, 153, 0.36); color: #6ee7b7; }
        .rating-pill-hold { background: rgba(212, 168, 83, 0.16); border: 1px solid #d4a853; color: #e6c378; }
        .rating-pill-sell { background: rgba(251, 113, 133, 0.15); border: 1px solid rgba(251, 113, 133, 0.45); color: #fda4af; }
        .rating-pill-strong-sell { background: rgba(251, 113, 133, 0.25); border: 1px solid #fb7185; color: #fda4af; }

        .stock-kpi-card {
            padding: 14px 18px;
            border-radius: 12px;
            border: 1px solid var(--line);
            background: var(--surface);
            box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.03);
            transition: transform 180ms var(--ease-out-quint), border-color 180ms ease;
        }
        .stock-kpi-card:hover {
            transform: translateY(-1px);
            border-color: rgba(212, 168, 83, 0.38);
        }
        .stock-kpi-title {
            font-size: 0.68rem;
            color: #9ca3af;
            text-transform: uppercase;
            font-weight: 700;
            letter-spacing: 0.06em;
            margin-bottom: 6px;
        }
        .stock-kpi-val { font-size: 1.55rem; font-weight: 800; line-height: 1.1; }

        /* --- Tactile Buttons, Popovers & Expanders (WCAG AA Touch Targets) --- */
        div[data-testid="stButton"] button,
        div[data-testid="stDownloadButton"] button,
        div[data-testid="stPopover"] button {
            border-radius: 10px;
            font-weight: 600;
            min-height: 38px !important;
            transition: transform 120ms ease, border-color 160ms ease, background-color 160ms ease, box-shadow 160ms ease !important;
        }
        div[data-testid="stButton"] button:hover,
        div[data-testid="stDownloadButton"] button:hover,
        div[data-testid="stPopover"] button:hover {
            transform: translateY(-1px);
            border-color: rgba(212, 168, 83, 0.48) !important;
            box-shadow: 0 4px 14px -2px rgba(212, 168, 83, 0.14) !important;
        }
        div[data-testid="stButton"] button:active,
        div[data-testid="stDownloadButton"] button:active,
        div[data-testid="stPopover"] button:active {
            transform: scale(0.98) !important;
        }
        div[data-testid="stButton"] button:focus-visible,
        div[data-testid="stDownloadButton"] button:focus-visible,
        div[data-testid="stPopover"] button:focus-visible,
        div[data-testid="stSegmentedControl"] button:focus-visible {
            outline: 2px solid #d4a853 !important;
            outline-offset: 2px !important;
        }
        details[data-testid="stExpander"] summary {
            border-radius: 8px;
            transition: background-color 180ms ease !important;
        }
        details[data-testid="stExpander"] summary:hover {
            background-color: rgba(212, 168, 83, 0.04) !important;
        }

        /* --- Structured Empty States & Callouts --- */
        .empty-state-card {
            padding: 32px 24px;
            border-radius: 12px;
            border: 1px dashed rgba(212, 168, 83, 0.24);
            background: rgba(17, 20, 27, 0.60);
            text-align: center;
            margin: 16px 0;
        }
        .empty-state-title {
            font-size: 1.05rem;
            font-weight: 700;
            color: #f3f4f6;
            margin-bottom: 6px;
        }
        .empty-state-desc {
            font-size: 0.82rem;
            color: #9ca3af;
            max-width: 480px;
            margin: 0 auto 16px;
            line-height: 1.5;
        }

        /* --- Institutional Skeleton System (GPU-composited opacity animation) --- */
        .fv-skeleton-card {
            background: var(--surface);
            border: 1px solid var(--line);
            border-radius: 12px;
            padding: 16px;
            height: 100%;
            min-height: 220px;
        }
        .fv-skeleton-card.rank-1 { border-top: 2px solid #d4a853; }
        .fv-skeleton-card.rank-2 { border-top: 2px solid #cbd5e1; }
        .fv-skeleton-card.rank-3 { border-top: 2px solid #b87333; }

        .fv-skeleton-bone {
            background: rgba(255, 255, 255, 0.08);
            animation: fvSkeletonOpacity 1.5s ease-in-out infinite;
            will-change: opacity;
            border-radius: 4px;
        }

        .fv-skeleton-kpi {
            background: var(--surface);
            border: 1px solid var(--line);
            border-radius: 12px;
            padding: 12px 16px;
            min-height: 68px;
        }

        /* --- Accessibility: Reduced Motion Fallback --- */
        @media (prefers-reduced-motion: reduce) {
            *, *::before, *::after {
                animation-duration: 0.01ms !important;
                animation-iteration-count: 1 !important;
                transition-duration: 0.01ms !important;
                scroll-behavior: auto !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_podium_skeleton(count: int = 3) -> None:
    """Render pixel-perfect skeleton cards mirroring the 3 podium cards."""
    ranks = {1: "rank-1", 2: "rank-2", 3: "rank-3"}
    cols = st.columns(count)
    for rank in range(1, count + 1):
        with cols[rank - 1]:
            st.markdown(
                f"""
                <div class="fv-skeleton-card {ranks.get(rank, '')}">
                  <div style="display:flex;justify-content:space-between;align-items:center">
                    <div class="fv-skeleton-bone" style="height:12px;width:32%"></div>
                    <div class="fv-skeleton-bone" style="height:18px;width:24%;border-radius:999px"></div>
                  </div>
                  <div style="margin:14px 0 10px;min-height:38px">
                    <div class="fv-skeleton-bone" style="height:14px;width:82%;margin-bottom:6px"></div>
                    <div class="fv-skeleton-bone" style="height:12px;width:55%"></div>
                  </div>
                  <div style="display:flex;align-items:baseline;gap:6px;margin:8px 0 4px">
                    <div class="fv-skeleton-bone" style="height:28px;width:40%"></div>
                    <div class="fv-skeleton-bone" style="height:12px;width:20%"></div>
                  </div>
                  <div class="score-bar-track" style="margin:4px 0 10px">
                    <div class="fv-skeleton-bone" style="height:100%;width:100%"></div>
                  </div>
                  <div class="card-metrics">
                    <div>
                      <div class="fv-skeleton-bone" style="height:8px;width:60%;margin-bottom:4px"></div>
                      <div class="fv-skeleton-bone" style="height:14px;width:75%"></div>
                    </div>
                    <div>
                      <div class="fv-skeleton-bone" style="height:8px;width:60%;margin-bottom:4px"></div>
                      <div class="fv-skeleton-bone" style="height:14px;width:75%"></div>
                    </div>
                    <div>
                      <div class="fv-skeleton-bone" style="height:8px;width:60%;margin-bottom:4px"></div>
                      <div class="fv-skeleton-bone" style="height:14px;width:75%"></div>
                    </div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_stock_screener_skeleton() -> None:
    """Render skeleton placeholder matching the 4 macro KPI cards and screener board."""
    cols = st.columns(4)
    for col in cols:
        with col:
            st.markdown(
                """
                <div class="fv-skeleton-kpi">
                  <div class="fv-skeleton-bone" style="height:10px;width:60%;margin-bottom:8px"></div>
                  <div class="fv-skeleton-bone" style="height:24px;width:45%"></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    st.markdown('<div class="fv-skeleton-bone" style="height:160px;width:100%;margin-top:16px;border-radius:12px"></div>', unsafe_allow_html=True)


render_skeleton_cards = render_podium_skeleton


def _clean_scheme_name(name: str, max_chars: int = 42) -> str:
    """Strip redundant mutual fund share class verbiage for crisp chart legends and tables."""
    cleaned = (
        str(name)
        .replace(" - Direct Plan - Growth Option", "")
        .replace(" - Direct Plan - Growth", "")
        .replace(" - Direct Growth", "")
        .replace(" Direct Growth", "")
        .replace(" - Regular Plan - Growth", "")
        .replace(" - Growth Option", "")
        .replace(" - Growth", "")
        .strip()
    )
    if len(cleaned) > max_chars:
        return cleaned[: max_chars - 1] + "…"
    return cleaned


def apply_modern_plotly_theme(figure: go.Figure) -> go.Figure:
    has_title = bool(figure.layout.title and getattr(figure.layout.title, "text", None))
    has_legend = any(
        getattr(trace, "showlegend", True) is not False and bool(getattr(trace, "name", None))
        for trace in figure.data
    ) and getattr(figure.layout, "showlegend", True) is not False

    # Institutional 3-Tier Vertical Rhythm:
    # Row 1 (y=0.98 container, xref=paper, x=0.0): Chart title aligned with data grid at ~10px canvas top
    # Row 2 (y=1.02 paper, xref=paper, x=0.0): Horizontal legend sitting cleanly above plot area
    # Row 3 (top_margin): Plot area & Y-axis top tick (starts at 92px with title+legend, or 60px with title only)
    if has_title and has_legend:
        top_margin = 92
        title_y = 0.98
    elif has_title:
        top_margin = 60
        title_y = 0.98
    elif has_legend:
        top_margin = 48
        title_y = 0.98
    else:
        top_margin = 28
        title_y = 0.98

    layout_updates: dict[str, Any] = {
        "transition": {"duration": 320, "easing": "cubic-in-out"},
        "uirevision": "folioverdict-keep-zoom",
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(17,20,27,0.55)",
        "font": {
            "family": "-apple-system, BlinkMacSystemFont, 'SF Pro Display', 'Segoe UI', Roboto, Helvetica, Arial, sans-serif",
            "color": "#9CA3AF",
            "size": 12,
        },
        "hovermode": "x unified",
        "hoverlabel": {
            "bgcolor": "#151922",
            "bordercolor": "rgba(212,168,83,0.45)",
            "font": {"color": "#F3F4F6", "size": 12},
        },
        "margin": {"l": 56, "r": 28, "t": top_margin, "b": 46},
        "colorway": ["#D4A853", "#60A5FA", "#34D399", "#FB7185", "#A78BFA", "#E5E7EB"],
        "legend": {
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"color": "#D1D5DB", "size": 11},
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0.0,
            "xref": "paper",
        },
    }
    if has_title:
        layout_updates["title"] = {
            "text": figure.layout.title.text,
            "xref": "paper",
            "x": 0.0,
            "yref": "container",
            "y": title_y,
            "xanchor": "left",
            "yanchor": "top",
            "font": {"size": 13.5, "color": "#F3F4F6"},
        }

    figure.update_layout(**layout_updates)
    axis_style = {
        "gridcolor": "rgba(255,255,255,0.05)",
        "zeroline": False,
        "linecolor": "rgba(255,255,255,0.09)",
        "tickfont": {"color": "#9CA3AF", "size": 11},
        "automargin": True,
    }
    figure.update_xaxes(**axis_style)
    figure.update_yaxes(**axis_style)
    for trace in figure.data:
        if "lines" in (getattr(trace, "mode", "") or ""):
            line_style = trace.line.to_plotly_json()
            line_style.update({"shape": "spline", "width": 2.5})
            trace.update(line=line_style)
    return figure


def format_inr(
    value: float,
    precision: int = 2,
    show_symbol: bool = True,
    compact: bool = True,
) -> str:
    """Format currency following Indian numbering standards (₹Cr / ₹L / Indian comma grouping)."""
    if value is None or not np.isfinite(value):
        return "N/A"
    sign = "-" if value < 0 else ""
    abs_val = abs(value)
    symbol = "₹" if show_symbol else ""

    if compact:
        if abs_val >= 10_000_000:
            return f"{sign}{symbol}{abs_val / 10_000_000:.{precision}f} Cr"
        if abs_val >= 100_000:
            return f"{sign}{symbol}{abs_val / 100_000:.{precision}f} L"

    int_part = int(abs_val)
    dec_part = f"{abs_val - int_part:.{precision}f}"[1:] if precision > 0 else ""
    s = str(int_part)
    if len(s) > 3:
        last_three = s[-3:]
        rest = s[:-3]
        groups = []
        while len(rest) > 2:
            groups.insert(0, rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.insert(0, rest)
        formatted_int = ",".join(groups) + "," + last_three
    else:
        formatted_int = s
    return f"{sign}{symbol}{formatted_int}{dec_part}"


def format_delta(
    value: float,
    suffix: str = "%",
    precision: int = 2,
) -> tuple[str, str]:
    """Return formatted text with redundant directional indicator and semantic CSS class."""
    if value is None or not np.isfinite(value):
        return "N/A", "metric-pill-neutral"
    if value > 0:
        return f"▲ +{value:.{precision}f}{suffix}", "metric-pill-pos"
    elif value < 0:
        return f"▼ {value:.{precision}f}{suffix}", "metric-pill-neg"
    return f"0.00{suffix}", "metric-pill-neutral"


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

    parallel_results = fetch_schemes_parallel(peer_pool, lookback_years=lookback_years)

    for fund in peer_pool:
        code = int(fund["scheme_code"])
        result = parallel_results.get(code) or fetch_scheme_history(code, lookback_years)
        history = result["history"]
        if result["error"]:
            warnings.append(f"{fund['scheme_name']}: {result['error']}")
            continue

        histories[code] = history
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
                "scheme_code": code,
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


def _render_pdf_popover_content(
    rated: pd.DataFrame,
    histories: dict[int, pd.DataFrame],
    weights: dict[str, float],
) -> None:
    if rated.empty:
        st.caption("No rated funds available to export.")
        return
    st.markdown("**1-Page Institutional Factsheet**")
    row_by_code = {int(row["scheme_code"]): row for _, row in rated.iterrows()}
    fund_codes = list(row_by_code)
    selected_code = st.selectbox(
        "Select Fund",
        options=fund_codes,
        format_func=lambda code: str(row_by_code[code]["scheme_name"]),
        key="popover_tearsheet_code",
    )
    selected_row = row_by_code[int(selected_code)]
    nav_history = histories.get(int(selected_code), pd.DataFrame(columns=["date", "nav"]))

    # Weight signature to invalidate cached PDF if user modified weights
    weight_sig = "_".join(f"{k}:{v:.1f}" for k, v in sorted(weights.items()))
    pdf_key = f"pdf_blob_{int(selected_code)}_{weight_sig}"

    if pdf_key not in st.session_state:
        st.caption("Generate a 300-DPI institutional PDF with factor breakdown, NAV trajectories, and downside diagnostics.")
        if st.button("Compile Tear-Sheet PDF", key="btn_compile_tearsheet", icon=":material/picture_as_pdf:", width="stretch"):
            from pdf_generator import generate_fund_tearsheet_pdf
            with st.spinner("Compiling institutional tear-sheet..."):
                try:
                    st.session_state[pdf_key] = generate_fund_tearsheet_pdf(
                        fund_row=selected_row,
                        peer_df=rated,
                        nav_df=nav_history,
                        weights=weights,
                    )
                    st.rerun()
                except Exception as error:
                    st.error(f"Generation error: {error}")
    else:
        pdf_bytes = st.session_state[pdf_key]
        scheme_code = int(selected_row["scheme_code"])
        date_str = pd.Timestamp.now().strftime("%Y%m%d")
        st.download_button(
            label="Download PDF Tear-Sheet",
            data=pdf_bytes,
            file_name=f"FolioVerdict_TearSheet_{scheme_code}_{date_str}.pdf",
            mime="application/pdf",
            icon=":material/download:",
            width="stretch",
            key="download_popover_pdf",
        )
        if st.button("Re-compile", key="btn_recompile_tearsheet", icon=":material/refresh:", width="stretch"):
            st.session_state.pop(pdf_key, None)
            st.rerun()


def _render_methodology_popover_content() -> None:
    """Render comprehensive educational tabs inside the Methodology header popover."""
    st.markdown("**FolioVerdict Quantitative Framework**")
    m_tab1, m_tab2, m_tab3, m_tab4 = st.tabs([
        "Factor Model",
        "Star Distribution",
        "SEBI Stress Test",
        "FY27 Tax Rules",
    ])
    with m_tab1:
        st.markdown(
            r"""
            **5-Factor Peer-Relative Engine**
            - **3Y Rolling Return**: Compounded annual growth rate evaluated continuously to eliminate endpoint sensitivity bias.
            - **Sharpe Ratio**: Annualized excess return over risk-free rate ($R_f$) divided by annualized total volatility ($\sigma$).
            - **Sortino Ratio**: Excess return divided by downside semi-variance (ignoring upside volatility).
            - **Drawdown Protection**: Normalized inverse of maximum peak-to-trough decline over the lookback horizon.
            - **Expense Ratio (TER)**: Inverse scoring rewarding low AMC overhead drag.
            
            *Normalization*: Raw metrics are winsorized at 5th/95th percentiles to eliminate extreme outliers and Min-Max rescaled to $[0, 100]$.
            """
        )
    with m_tab2:
        st.markdown(
            """
            **Institutional Bell-Curve Star Cutoffs**
            - **5 Stars (★★★★★)**: Top **10.0%** of peer composite scores.
            - **4 Stars (★★★★☆)**: Next **22.5%** of peer composite scores.
            - **3 Stars (★★★☆☆)**: Middle **35.0%** of peer composite scores.
            - **2 Stars (★★☆☆☆)**: Next **22.5%** of peer composite scores.
            - **1 Star  (★☆☆☆☆)**: Bottom **10.0%** of peer composite scores.
            """
        )
    with m_tab3:
        st.markdown(
            """
            **SEBI / AMFI Liquidity Stress Testing**
            - Models estimated trading days required to liquidate 25% and 50% of fund portfolio without exceeding 10% average daily trading volume.
            - **Penalty Deduction**: If 50% liquidation exceeds the threshold (default: 10 days), a linear illiquidity deduction up to 15 composite points is applied to final star ratings.
            """
        )
    with m_tab4:
        st.markdown(
            r"""
            **Indian FY 2026–27 Capital Gains Framework**
            - **STCG (Holding $\le$ 365 Days)**: Taxed at **20.0%** flat + 4% health & education cess (Effective: **20.8%**).
            - **LTCG (Holding > 365 Days)**: Taxed at **12.5%** flat above ₹1.25 Lakh annual exemption bucket + 4% cess (Effective: **13.0%**).
            - **FIFO Allocation**: Exact trading-day first-in, first-out lot liquidation with AMC exit load deduction.
            """
        )


def _render_podium_cards(rated: pd.DataFrame) -> None:
    st.markdown('<p class="section-kicker">Peer podium</p>', unsafe_allow_html=True)
    podium_columns = st.columns(3)
    rank_styles = {1: "rank-1", 2: "rank-2", 3: "rank-3"}
    medal_colors = {1: "#D4A853", 2: "#CBD5E1", 3: "#B87333"}
    medal_labels = {1: "01 · GOLD", 2: "02 · SILVER", 3: "03 · BRONZE"}
    for rank, (_, fund) in enumerate(rated.head(3).iterrows(), start=1):
        rolling_return = fund.get("rolling_return")
        sharpe = fund.get("sharpe")
        drawdown = fund.get("max_drawdown")
        
        if pd.notna(rolling_return):
            ret_val = float(rolling_return)
            ret_str, ret_cls = format_delta(ret_val, suffix="%", precision=2)
        else:
            ret_str, ret_cls = "N/A", "metric-pill-neutral"
            
        sharpe_str = f"{float(sharpe):.2f}" if pd.notna(sharpe) else "N/A"
        dd_str = f"▼ -{float(drawdown):.2f}%" if pd.notna(drawdown) else "N/A"

        score_val = float(fund.get("composite_score", 50.0))
        star_val = int(fund.get("star_rating", 3))
        card = f"""
        <div class="glass-card podium-card {rank_styles[rank]} fv-card-stagger-{rank}">
          <div class="podium-top">
            <span class="rank-medal" style="display:inline-flex;align-items:center;gap:6px;color:{medal_colors[rank]}">
              {render_icon("trophy" if rank == 1 else "medal", size=15, color=medal_colors[rank])}
              <span>{medal_labels[rank]}</span>
            </span>
            <span class="star-badge" style="background:transparent;border:0;padding:0">{render_star_svgs(star_val, size=13)}</span>
          </div>
          <div class="fund-title">{html.escape(str(fund['scheme_name']))}</div>
          <div class="score-line"><span class="score-value">{score_val:.1f}</span><span class="score-max">/ 100</span></div>
          <div class="score-bar-track"><div class="score-bar-fill" style="width:{score_val:.1f}%"></div></div>
          <div class="card-metrics">
            <div><span class="mini-label">3Y ROLLING CAGR</span><span class="mini-value {ret_cls}">{ret_str}</span></div>
            <div><span class="mini-label">SHARPE RATIO</span><span class="mini-value metric-pill-gold">{sharpe_str}</span></div>
            <div><span class="mini-label">MAX DRAWDOWN</span><span class="mini-value metric-pill-neg">{dd_str}</span></div>
          </div>
        </div>
        """
        with podium_columns[rank - 1]:
            st.markdown(card, unsafe_allow_html=True)


def _render_search_and_pool() -> None:
    st.markdown(
        """
        <div class="workspace-header">
          <div>
            <h2 class="workspace-title">AMFI Directory &amp; Peer Group Manager</h2>
            <p class="workspace-subtitle">Search live AMFI / MFAPI universe, configure expense ratios, and curate custom peer groups for relative rating.</p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    
    pool = st.session_state.get("peer_pool", [])
    mean_ter = float(pd.DataFrame(pool)["expense_ratio"].mean()) if pool else 0.0
    lookback = st.session_state.get("lookback_years", 5)
    
    k1, k2, k3 = st.columns(3)
    with k1:
        st.markdown(
            f"""<div class="stock-kpi-card fv-card-stagger-1"><div class="stock-kpi-title">Active Universe</div>
            <div class="stock-kpi-val" style="color:#F3F4F6">{len(pool)} <span style="font-size:0.8rem;color:#9CA3AF">Schemes</span></div></div>""",
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f"""<div class="stock-kpi-card fv-card-stagger-2"><div class="stock-kpi-title">Mean Expense Ratio</div>
            <div class="stock-kpi-val" style="color:#60A5FA">{mean_ter:.2f}% <span style="font-size:0.8rem;color:#9CA3AF">TER</span></div></div>""",
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f"""<div class="stock-kpi-card fv-card-stagger-3"><div class="stock-kpi-title">Lookback Span</div>
            <div class="stock-kpi-val" style="color:#D4A853">{lookback} <span style="font-size:0.8rem;color:#9CA3AF">Years</span></div></div>""",
            unsafe_allow_html=True,
        )

    st.markdown('<p class="section-kicker" style="margin-top:24px">Live AMFI Directory Search</p>', unsafe_allow_html=True)
    with st.form("scheme_search_form"):
        query = st.text_input(
            "Search Indian Mutual Funds",
            placeholder="e.g. Nifty 50, Parag Parikh, HDFC Flexi Cap...",
            key="search_query",
            help="Query live AMFI master registry via MFAPI to find valid scheme codes.",
        )
        search_submitted = st.form_submit_button("Search AMFI / MFAPI")

    if search_submitted:
        try:
            st.session_state["search_results"] = search_schemes(query)
            st.session_state["search_error"] = None
        except Exception as error:
            st.session_state["search_results"] = []
            st.session_state["search_error"] = str(error)

    if st.session_state["search_error"]:
        st.warning("MFAPI search returned a temporary error. Try again shortly.")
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
                "Expense Ratio (%)", min_value=0.0, max_value=20.0, value=0.5, step=0.05,
                help="Total annual expense ratio (TER) for this fund.",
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
                st.toast(f"Added {selected['scheme_name']} to comparison pool.", icon=":material/check_circle:")
                st.success(f"Added {selected['scheme_name']} to the pool.")
    elif search_submitted and not st.session_state["search_error"]:
        st.info("No schemes matched that search query.")

    st.markdown('<p class="section-kicker" style="margin-top:24px">Active Comparison Pool</p>', unsafe_allow_html=True)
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
                "Scheme Code", disabled=True, format="%d", help="AMFI numerical scheme code."
            ),
            "scheme_name": st.column_config.TextColumn("Fund Name", disabled=True, help="Official mutual fund scheme title."),
            "expense_ratio": st.column_config.NumberColumn(
                "Expense Ratio (%)", min_value=0.0, max_value=20.0, step=0.01, format="%.2f %%",
                help="Adjustable TER (Total Expense Ratio) deducted by the AMC.",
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
                "colorscale": [[0, "#FB7185"], [0.5, "#D4A853"], [1, "#34D399"]],
                "cmin": 1,
                "cmax": 5,
                "showscale": True,
                "colorbar": {"title": "Stars", "tickvals": [1, 2, 3, 4, 5]},
                "line": {"color": "rgba(255,255,255,.45)", "width": 1},
                "opacity": 0.92,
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
    st.plotly_chart(apply_modern_plotly_theme(figure), width="stretch", config=PLOTLY_CONFIG)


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
        ("#D4A853", "rgba(212,168,83,.22)"),
        ("#60A5FA", "rgba(96,165,250,.18)"),
        ("#34D399", "rgba(52,211,153,.18)"),
        ("#A78BFA", "rgba(167,139,250,.18)"),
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
            "domain": {"y": [0.03, 0.86]},
            "bgcolor": "rgba(17,20,27,.55)",
            "radialaxis": {"visible": True, "range": [0, 100], "gridcolor": "rgba(255,255,255,.08)", "tickfont": {"color": "#9CA3AF"}},
            "angularaxis": {"gridcolor": "rgba(255,255,255,.08)", "linecolor": "rgba(255,255,255,.10)", "tickfont": {"color": "#D1D5DB"}},
        },
        height=500,
    )
    st.plotly_chart(apply_modern_plotly_theme(figure), width="stretch", config=PLOTLY_CONFIG)


def _render_growth_chart(
    peer_pool: list[dict[str, Any]], histories: dict[int, pd.DataFrame]
) -> None:
    initial_amount = st.number_input(
        "Starting lump sum (₹)",
        min_value=1_000,
        max_value=1_000_000,
        value=10_000,
        step=5_000,
        key="growth_initial_amount",
    )
    colors = ["#D4A853", "#60A5FA", "#34D399", "#FB7185", "#A78BFA", "#E5E7EB"]
    figure = go.Figure()
    for index, fund in enumerate(peer_pool):
        history = histories.get(int(fund["scheme_code"]))
        if history is None or history.empty:
            continue
        chart_history = downsample_series(history, max_points=300)
        values = chart_history["nav"] / history["nav"].iloc[0] * initial_amount
        final_corpus = float(history["nav"].iloc[-1] / history["nav"].iloc[0] * initial_amount)
        color = colors[index % len(colors)]
        clean_name = _clean_scheme_name(fund["scheme_name"], max_chars=24)
        figure.add_trace(
            go.Scatter(
                x=chart_history["date"],
                y=values,
                mode="lines",
                name=clean_name,
                line={"color": color, "width": 2.5, "shape": "spline"},
                customdata=np.full(len(values), final_corpus),
                hovertemplate=(
                    f"<b>{clean_name}</b><br>%{{x|%d %b %Y}}<br>Value: ₹%{{y:,.0f}}"
                    "<br>Final corpus: ₹%{customdata:,.0f}<extra></extra>"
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
                "bgcolor": "#11141B",
                "activecolor": "#8C6823",
                "font": {"color": "#F3F4F6"},
                "x": 1.0,
                "xanchor": "right",
                "y": 1.15,
                "yanchor": "bottom",
            },
            "rangeslider": {"visible": False},
        },
        yaxis_title="Corpus value (₹)",
        height=480,
    )
    st.plotly_chart(apply_modern_plotly_theme(figure), width="stretch", config=PLOTLY_CONFIG)


def _render_drawdown_chart(
    peer_pool: list[dict[str, Any]], histories: dict[int, pd.DataFrame]
) -> None:
    colors = ["#D4A853", "#60A5FA", "#34D399", "#FB7185", "#A78BFA", "#E5E7EB"]
    figure = go.Figure()
    for index, fund in enumerate(peer_pool):
        history = histories.get(int(fund["scheme_code"]))
        if history is None or history.empty:
            continue
        chart_history = downsample_series(history, max_points=300)
        drawdown = (chart_history["nav"] / chart_history["nav"].cummax() - 1) * 100
        color = colors[index % len(colors)]
        rgb = tuple(int(color[offset:offset + 2], 16) for offset in (1, 3, 5))
        clean_name = _clean_scheme_name(fund["scheme_name"], max_chars=36)
        figure.add_trace(
            go.Scatter(
                x=chart_history["date"],
                y=drawdown,
                mode="lines",
                name=clean_name,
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
    st.plotly_chart(apply_modern_plotly_theme(figure), width="stretch", config=PLOTLY_CONFIG)


def _reset_weights() -> None:
    st.session_state["risk_profile"] = "Balanced"
    for metric, value in PRESETS["Balanced"].items():
        st.session_state[WEIGHT_KEYS[metric]] = value


def _render_weight_allocation(weights: dict[str, float]) -> None:
    colors = ["#D4A853", "#60A5FA", "#34D399", "#FB7185", "#A78BFA"]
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
                insidetextfont={"size": 10, "color": "#090B0F"},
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
    st.plotly_chart(figure, width="stretch", config=PLOTLY_CONFIG)
    st.caption(" · ".join(
        f"{WEIGHT_LABELS[metric].replace('3Y ', '')}: {share:.0%}"
        for metric, share in weights.items()
    ))


def _format_lakh(value: float) -> str:
    return format_inr(value, precision=2)


def _format_xirr(value: float) -> str:
    return "N/A" if not np.isfinite(value) else f"{value * 100:.2f}%"


def _load_simulator_history(scheme_code: int, years: int) -> tuple[pd.DataFrame, str | None]:
    result = fetch_scheme_history(scheme_code, years)
    return result["history"], result["error"]


def _sip_summary_card(
    title: str,
    main: str,
    detail: str,
    accent: str,
    badge: str = "",
    stagger_idx: int = 1,
    icon_name: str = "wallet",
) -> str:
    acc_l = accent.lower()
    if any(c in acc_l for c in ("34d399", "10b981")):
        badge_cls = "emerald"
    elif any(c in acc_l for c in ("60a5fa", "38bdf8", "22d3ee")):
        badge_cls = "blue"
    elif any(c in acc_l for c in ("d4a853", "e6c378", "f59e0b")):
        badge_cls = "amber"
    elif any(c in acc_l for c in ("fda4af", "fb7185", "f43f5e")):
        badge_cls = "rose"
    else:
        badge_cls = "slate"
    return f"""
    <div class="glass-card summary-card fv-card-stagger-{stagger_idx}" style="min-height:160px">
      <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:6px">
        <div class="stock-kpi-title" style="margin:0">{html.escape(title)}</div>
        <span class="fv-icon-badge {badge_cls}">{render_icon(icon_name, size=14, color=accent)}</span>
      </div>
      <div class="summary-main" style="color:{accent};font-size:1.6rem;font-weight:800;line-height:1;margin:8px 0;font-variant-numeric:tabular-nums">{html.escape(main)}</div>
      <div style="color:#9ca3af;font-size:0.75rem">{html.escape(detail)}</div>
      {f'<div style="margin-top:8px;font-size:0.7rem;color:#E6C378">{html.escape(badge)}</div>' if badge else ''}
    </div>
    """


def _render_sip_wealth_chart(
    trajectories: list[tuple[str, pd.DataFrame]],
) -> None:
    figure = go.Figure()
    palette = ["#D4A853", "#60A5FA"]
    first_trajectory = next((frame for _, frame in trajectories if not frame.empty), None)
    if first_trajectory is not None:
        downsampled_first = downsample_series(first_trajectory, max_points=300)
        figure.add_trace(
            go.Scatter(
                x=downsampled_first["date"],
                y=downsampled_first["total_invested"],
                name="Invested Principal",
                mode="lines",
                line={"color": "#94A3B8", "width": 2, "dash": "dash"},
                hovertemplate="%{x|%d %b %Y}<br>Invested ₹%{y:,.0f}<extra></extra>",
            )
        )
    for index, (name, trajectory) in enumerate(trajectories):
        if trajectory.empty:
            continue
        downsampled_traj = downsample_series(trajectory, max_points=300)
        color = palette[index % len(palette)]
        clean_name = _clean_scheme_name(name, max_chars=34)
        figure.add_trace(
            go.Scatter(
                x=downsampled_traj["date"],
                y=downsampled_traj["market_value"],
                name=f"{clean_name} (Gross)",
                mode="lines",
                line={"color": color, "width": 2.8, "shape": "spline"},
                fill="tozeroy",
                fillcolor="rgba(212,168,83,.11)" if index == 0 else "rgba(96,165,250,.09)",
                hovertemplate="%{x|%d %b %Y}<br>Portfolio ₹%{y:,.0f}<extra>%{fullData.name}</extra>",
            )
        )
    figure.update_layout(title="SIP wealth compounding", xaxis_title="Date", yaxis_title="Portfolio value (₹)", height=420)
    st.plotly_chart(apply_modern_plotly_theme(figure), width="stretch", config=PLOTLY_CONFIG)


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
            increasing={"marker": {"color": "#34D399"}},
            decreasing={"marker": {"color": "#FB7185"}},
            totals={"marker": {"color": "#D4A853"}},
            hovertemplate="%{x}<br>₹%{y:,.0f}<extra></extra>",
        )
    )
    figure.update_layout(title="Post-tax take-home waterfall", yaxis_title="Amount (₹)", height=400)
    st.plotly_chart(apply_modern_plotly_theme(figure), width="stretch", config=PLOTLY_CONFIG)


@st.fragment
def _render_sip_simulator(peer_pool: list[dict[str, Any]]) -> None:
    from simulators import calculate_post_tax_takehome, simulate_sip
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
    pre_xirr_str = f"▲ +{summary['pre_tax_xirr']*100:.2f}% pre-tax XIRR" if np.isfinite(summary["pre_tax_xirr"]) else "N/A pre-tax XIRR"
    post_xirr_str = f"▲ +{post_tax['post_tax_xirr']*100:.2f}% post-tax XIRR" if np.isfinite(post_tax["post_tax_xirr"]) else "N/A post-tax XIRR"
    cards = [
        _sip_summary_card("Total invested principal", _format_lakh(summary["total_invested"]), units_text, "#F3F4F6", stagger_idx=1, icon_name="wallet"),
        _sip_summary_card("Pre-tax corpus", _format_lakh(summary["gross_corpus"]), pre_xirr_str, "#D4A853", stagger_idx=2, icon_name="trending_up"),
        _sip_summary_card("Total friction drag", _format_lakh(friction), f"Exit load + tax incl. {format_inr(post_tax['cess'], compact=False)} cess", "#FB7185", badge=f"Est. TER drag {format_inr(post_tax['estimated_ter_drag'], compact=False)}", stagger_idx=3, icon_name="percent"),
        _sip_summary_card("Net take-home", _format_lakh(post_tax["net_take_home_corpus"]), post_xirr_str, "#34D399", stagger_idx=4, icon_name="receipt"),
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

    with st.expander(f"FIFO installment ledger ({len(post_tax['ledger'])} lots)", expanded=False, icon=":material/receipt_long:"):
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
    from simulators import run_star_trap_backtest
    st.markdown('<p class="section-kicker">Three-year historical time split · no look-ahead</p>', unsafe_allow_html=True)
    if not peer_pool:
        st.info("Add funds to the active peer pool to run the historical backtest.")
        return
    histories: dict[int, pd.DataFrame] = {}
    load_errors = []
    parallel_histories = fetch_schemes_parallel(peer_pool, lookback_years=10)
    for fund in peer_pool:
        code = int(fund["scheme_code"])
        res = parallel_histories.get(code)
        history = res["history"] if res else pd.DataFrame()
        error = res["error"] if res else "No NAV history."
        if error or history.empty:
            load_errors.append(f"{fund['scheme_name']}: {error or 'No NAV history.'}")
        else:
            histories[code] = history
    result = run_star_trap_backtest(histories, peer_pool, weights, rf_rate=rf_rate)
    for message in load_errors:
        st.warning(message)
    if result["excluded"]:
        st.info("Excluded for less than six years of usable history: " + ", ".join(result["excluded"]))
    results = result["results"]
    if results.empty:
        st.markdown(
            """
            <div class="empty-state-card">
              <div class="empty-state-title">Insufficient Historical NAV Depth</div>
              <div class="empty-state-desc">
                The Star Trap backtester enforces a strict 6-year non-overlapping window: 
                <strong>3 years in-sample</strong> to simulate historical star ratings without look-ahead bias, 
                and <strong>3 subsequent years out-of-sample</strong> to measure actual forward performance.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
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
        fillcolor="rgba(251,113,133,.10)", line={"width": 0}, layer="below",
    )
    status_colors = {
        "▼ Star Trap": "#FB7185",
        "▲ Consistent Compounder": "#34D399",
        "▲ Rising Star": "#D4A853",
        "— Neutral": "#9CA3AF",
    }
    for status, group in results.groupby("status"):
        clean_names = [_clean_scheme_name(s, max_chars=24) for s in group["scheme_name"]]
        score_fig.add_trace(
            go.Scatter(
                x=group["past_composite_score"],
                y=group["forward_3y_cagr"],
                mode="markers",
                customdata=clean_names,
                name=status,
                marker={"size": 13, "color": status_colors.get(status, "#9CA3AF"), "line": {"color": "rgba(255,255,255,.55)", "width": 1.2}},
                hovertemplate="<b>%{customdata}</b><br>Past score: %{x:.1f}<br>Forward CAGR: %{y:.2f}%<extra>%{fullData.name}</extra>",
            )
        )
    score_fig.add_vline(x=65, line_dash="dash", line_color="rgba(156,163,175,.55)")
    score_fig.add_hline(y=median_forward, line_dash="dash", line_color="rgba(156,163,175,.55)")
    score_fig.update_layout(
        title="In-Sample Composite Score vs. Subsequent 3Y CAGR",
        xaxis={"title": "Composite score 3Y ago", "range": [score_min, score_max + 5]},
        yaxis={"title": "Actual subsequent 3Y CAGR (%)", "range": [min(forward_min - 2, median_forward - 2), max(forward_max + 2, median_forward + 2)]},
        height=480,
    )
    st.plotly_chart(apply_modern_plotly_theme(score_fig), width="stretch", config=PLOTLY_CONFIG)

    migration = go.Figure()
    clean_migration_names = [_clean_scheme_name(s, max_chars=24) for s in results["scheme_name"]]
    migration.add_trace(go.Bar(x=clean_migration_names, y=results["in_sample_cagr"], name="In-sample 3Y CAGR", marker_color="#60A5FA"))
    migration.add_trace(go.Bar(x=clean_migration_names, y=results["forward_3y_cagr"], name="Forward 3Y CAGR", marker_color="#D4A853"))
    migration.update_layout(title="Three-year return migration", barmode="group", xaxis_title="Fund", yaxis_title="CAGR (%)", height=450)
    st.plotly_chart(apply_modern_plotly_theme(migration), width="stretch", config=PLOTLY_CONFIG)


def _sync_regulatory_peer_data(peer_pool: list[dict[str, Any]]) -> None:
    from regulatory_intelligence import default_holdings_for_peer_pool, default_liquidity_metadata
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
    from regulatory_intelligence import compute_sebi_liquidity_scores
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

    with st.expander("Edit liquidity stress-test metadata", expanded=False, icon=":material/tune:"):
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

    avg_score = float(scored["liquidity_score"].mean()) if not scored.empty else 0.0
    med_days = float(scored["days_to_liquidate_50pct"].median()) if not scored.empty else 0.0
    thresh = float(st.session_state["regulatory_penalty_threshold"])
    penalty_active = bool(st.session_state.get("regulatory_apply_penalty"))
    
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            f"""<div class="stock-kpi-card fv-card-stagger-1"><div class="stock-kpi-title">Peer Liquidity Health</div>
            <div class="stock-kpi-val" style="color:{'#34D399' if avg_score >= 60 else '#D4A853'}">{avg_score:.1f} <span style="font-size:0.75rem;color:#9CA3AF">/ 100</span></div></div>""",
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f"""<div class="stock-kpi-card fv-card-stagger-2"><div class="stock-kpi-title">Median 50% Liquidation</div>
            <div class="stock-kpi-val" style="color:{'#34D399' if med_days <= thresh else '#FDA4AF'}">{med_days:.1f} <span style="font-size:0.75rem;color:#9CA3AF">Days</span></div></div>""",
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f"""<div class="stock-kpi-card fv-card-stagger-3"><div class="stock-kpi-title">Penalty Threshold</div>
            <div class="stock-kpi-val" style="color:#60A5FA">{thresh:.1f} <span style="font-size:0.75rem;color:#9CA3AF">Days Max</span></div></div>""",
            unsafe_allow_html=True,
        )
    with k4:
        status_label = "ACTIVE" if penalty_active else "OFF"
        status_color = "#D4A853" if penalty_active else "#9CA3AF"
        st.markdown(
            f"""<div class="stock-kpi-card fv-card-stagger-4"><div class="stock-kpi-title">SEBI Penalty Status</div>
            <div class="stock-kpi-val" style="color:{status_color}">{status_label} <span style="font-size:0.75rem;color:#9CA3AF">{"-15 pts max" if penalty_active else "Unadjusted"}</span></div></div>""",
            unsafe_allow_html=True,
        )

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
            "Liquidity Score": st.column_config.ProgressColumn(
                "Liquidity Score", min_value=0, max_value=100, format="%.1f",
                help="Composite liquidity safety score based on liquidation horizon and cash buffers.",
            ),
            "AUM (₹ Cr)": st.column_config.NumberColumn(format="%.0f", help="Fund total assets in Indian Crores."),
            "Days · 25%": st.column_config.NumberColumn(format="%.1f days", help="Trading days required to liquidate 25% portfolio."),
            "Days · 50%": st.column_config.NumberColumn(format="%.1f days", help="Trading days required to liquidate 50% portfolio."),
        },
    )

    clean_fund_names = [_clean_scheme_name(s, max_chars=28) for s in scored["fund_name"]]
    bar = go.Figure()
    bar.add_trace(go.Bar(y=clean_fund_names, x=scored["days_to_liquidate_25pct"], name="25% Portfolio", orientation="h", marker_color="#60A5FA"))
    bar.add_trace(go.Bar(y=clean_fund_names, x=scored["days_to_liquidate_50pct"], name="50% Portfolio", orientation="h", marker_color="#D4A853"))
    bar.add_vline(x=float(st.session_state["regulatory_penalty_threshold"]), line_dash="dash", line_color="#FB7185", annotation_text="Penalty threshold")
    bar.update_layout(title="SEBI stress-test liquidation horizon", barmode="group", xaxis_title="Trading days to liquidate", height=390)
    st.plotly_chart(apply_modern_plotly_theme(bar), width="stretch", config=PLOTLY_CONFIG)

    bubble = go.Figure(
        go.Scatter(
            x=scored["aum_cr"],
            y=scored["days_to_liquidate_50pct"],
            mode="markers",
            customdata=[_clean_scheme_name(s, max_chars=28) for s in scored["fund_name"]],
            marker={"size": 14 + pd.to_numeric(scored["small_mid_cap_exposure_pct"], errors="coerce").fillna(0) * 0.35, "color": scored["liquidity_score"], "colorscale": [[0, "#FB7185"], [0.5, "#D4A853"], [1, "#34D399"]], "cmin": 0, "cmax": 100, "showscale": True, "colorbar": {"title": "Score"}, "line": {"color": "rgba(255,255,255,0.55)", "width": 1.2}},
            hovertemplate="<b>%{customdata}</b><br>AUM: ₹%{x:,.0f} Cr<br>50% Liquidation: %{y:.1f} days<extra></extra>",
        )
    )
    bubble.update_layout(title="AUM size vs. liquidation tail", xaxis_title="AUM (₹ Crores)", yaxis_title="Days to liquidate 50%", height=390)
    st.plotly_chart(apply_modern_plotly_theme(bubble), width="stretch", config=PLOTLY_CONFIG)


def _render_holdings_intelligence(peer_pool: list[dict[str, Any]]) -> None:
    from regulatory_intelligence import (
        calculate_portfolio_diversification_score,
        common_stocks_breakdown,
        compute_holdings_overlap,
        parse_uploaded_holdings_csv,
    )
    st.markdown('<p class="section-kicker">Portfolio holdings overlap &amp; diversification</p>', unsafe_allow_html=True)
    st.caption("Pre-seeded holdings are illustrative approximations, not current official disclosures. Upload AMC factsheet holdings for precise overlap estimates.")
    with st.expander("Upload custom holdings CSV", expanded=False, icon=":material/upload_file:"):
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
            colorscale=[[0, "#090B0F"], [0.25, "#1E293B"], [0.55, "#D4A853"], [1, "#FB7185"]],
            colorbar={"title": "Overlap %"},
            hovertemplate="%{y}<br>%{x}: %{z:.1f}% overlap<extra></extra>",
        )
    )
    heatmap.update_layout(title="Pairwise holdings overlap matrix", height=450, xaxis={"tickangle": -35})
    st.plotly_chart(apply_modern_plotly_theme(heatmap), width="stretch", config=PLOTLY_CONFIG)

    tab_stocks, tab_sectors = st.tabs(["Common Stock Breakdown", "Combined Sector Exposure"])
    with tab_stocks:
        if breakdown.empty:
            st.info("No common stock holdings for this pair.")
        else:
            butterfly = go.Figure()
            butterfly.add_trace(go.Bar(y=breakdown["stock_name"], x=breakdown["weight_in_A (%)"], name=fund_a, orientation="h", marker_color="#60A5FA"))
            butterfly.add_trace(go.Bar(y=breakdown["stock_name"], x=breakdown["weight_in_B (%)"], name=fund_b, orientation="h", marker_color="#D4A853"))
            butterfly.add_trace(go.Bar(y=breakdown["stock_name"], x=breakdown["overlapping_weight (%)"], name="Intersection", orientation="h", marker_color="#FB7185", opacity=0.85))
            butterfly.update_layout(title="Common stock weights", barmode="group", xaxis_title="Portfolio weight (%)", height=430)
            st.plotly_chart(apply_modern_plotly_theme(butterfly), width="stretch", config=PLOTLY_CONFIG)
            st.dataframe(breakdown.head(10), hide_index=True, width="stretch")
    with tab_sectors:
        sector_data = diversification["sector_exposure"]
        if sector_data.empty:
            st.info("Sector data is unavailable for this basket.")
        else:
            treemap = go.Figure(go.Treemap(labels=sector_data["sector"], parents=[""] * len(sector_data), values=sector_data["weight_pct"], marker={"colors": sector_data["weight_pct"], "colorscale": [[0, "#171B24"], [0.5, "#60A5FA"], [1, "#D4A853"]], "line": {"color": "#090B0F", "width": 2}}, texttemplate="%{label}<br>%{value:.1f}%", hovertemplate="%{label}<br>%{value:.1f}% exposure<extra></extra>"))
            treemap.update_layout(title="Combined sector concentration", height=400)
            st.plotly_chart(apply_modern_plotly_theme(treemap), width="stretch", config=PLOTLY_CONFIG)
            st.dataframe(sector_data.rename(columns={"sector": "Sector", "weight_pct": "Basket Weight (%)"}), hide_index=True, width="stretch")


def _render_regime_slicer(
    peer_pool: list[dict[str, Any]],
    rated: pd.DataFrame,
    weights: dict[str, float],
    rf_rate: float,
) -> None:
    from regulatory_intelligence import (
        HISTORICAL_REGIMES,
        MONTHLY_REGIMES,
        classify_nifty_months,
        evaluate_funds_by_regime,
        fetch_nifty_benchmark,
    )
    st.markdown('<p class="section-kicker">Market regime rating slicer</p>', unsafe_allow_html=True)
    regimes = [*HISTORICAL_REGIMES, *MONTHLY_REGIMES, "Custom Date Window"]
    selected_regime = st.selectbox("Market regime", regimes, key="regulatory_market_regime")
    if not peer_pool:
        st.info("Add funds to the active peer pool to evaluate market regimes.")
        return
    histories: dict[int, pd.DataFrame] = {}
    failures = []
    parallel_histories = fetch_schemes_parallel(peer_pool, lookback_years=10)
    for fund in peer_pool:
        code = int(fund["scheme_code"])
        res = parallel_histories.get(code)
        history = res["history"] if res else pd.DataFrame()
        error = res["error"] if res else "No NAV history"
        if error or history.empty:
            failures.append(f"{fund['scheme_name']}: {error or 'No NAV history'}")
        else:
            histories[code] = history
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
        scatter.add_shape(type="rect", x0=x_min, x1=100, y0=100, y1=y_max, fillcolor="rgba(212,168,83,.09)", line={"width": 0}, layer="below")
        clean_capture_names = [_clean_scheme_name(s, max_chars=24) for s in capture["scheme_name"]]
        scatter.add_trace(
            go.Scatter(
                x=capture["downside_capture_ratio"],
                y=capture["upside_capture_ratio"],
                mode="markers",
                customdata=clean_capture_names,
                marker={
                    "size": 13,
                    "color": capture["regime_star_rating"],
                    "colorscale": [[0, "#FB7185"], [0.5, "#D4A853"], [1, "#34D399"]],
                    "cmin": 1,
                    "cmax": 5,
                    "showscale": True,
                    "colorbar": {"title": "Stars"},
                    "line": {"color": "rgba(255,255,255,0.55)", "width": 1.2},
                },
                hovertemplate="<b>%{customdata}</b><br>Downside: %{x:.1f}%<br>Upside: %{y:.1f}%<extra></extra>",
            )
        )
        scatter.add_vline(x=100, line_dash="dash", line_color="#94A3B8")
        scatter.add_hline(y=100, line_dash="dash", line_color="#94A3B8")
        scatter.update_layout(title="Capture ratio quadrant · All-Weather Alpha shaded", xaxis_title="Downside Capture (%) · lower is better", yaxis_title="Upside Capture (%) · higher is better", height=450)
        st.plotly_chart(apply_modern_plotly_theme(scatter), width="stretch", config=PLOTLY_CONFIG)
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
        figure = go.Figure(go.Heatmap(z=migration.to_numpy(), x=migration.columns, y=migration.index, text=migration.to_numpy(), texttemplate="%{text:.0f}★", zmin=1, zmax=5, colorscale=[[0, "#171B24"], [0.5, "#D4A853"], [1, "#34D399"]], colorbar={"title": "Stars"}, hovertemplate="%{y}<br>%{x}: %{z:.0f} stars<extra></extra>"))
        figure.update_layout(title="Regime star-rating migration", height=380)
        st.plotly_chart(apply_modern_plotly_theme(figure), width="stretch", config=PLOTLY_CONFIG)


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
        from regulatory_intelligence import fetch_nifty_benchmark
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


def _render_stock_technical_chart(ticker: str, df_daily: pd.DataFrame) -> None:
    """Render interactive daily Candlestick + EMA-21/SMA-50 + RSI subplot."""
    if df_daily.empty or len(df_daily) < 15:
        return
    recent_df = df_daily.tail(120).copy()
    close = recent_df["Close"]
    ema21 = close.ewm(span=21, adjust=False).mean()
    sma50 = close.rolling(window=min(50, len(close)), min_periods=1).mean()

    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = (100 - (100 / (1 + rs))).fillna(50.0)

    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.72, 0.28],
    )

    fig.add_trace(
        go.Candlestick(
            x=recent_df.index,
            open=recent_df["Open"],
            high=recent_df["High"],
            low=recent_df["Low"],
            close=recent_df["Close"],
            name="Price",
            increasing_line_color="#34D399",
            decreasing_line_color="#FB7185",
            increasing_fillcolor="#34D399",
            decreasing_fillcolor="#FB7185",
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=recent_df.index, y=ema21, name="EMA-21", line={"color": "#60A5FA", "width": 1.5}),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=recent_df.index, y=sma50, name="SMA-50", line={"color": "#D4A853", "width": 1.5, "dash": "dash"}),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=recent_df.index, y=rsi, name="RSI (14)", line={"color": "#A78BFA", "width": 1.5}),
        row=2, col=1,
    )
    fig.add_hline(y=70, line_dash="dash", line_color="rgba(251,113,133,0.45)", row=2, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="rgba(52,211,153,0.45)", row=2, col=1)
    fig.add_hrect(y0=30, y1=70, fillcolor="rgba(255,255,255,0.02)", line_width=0, row=2, col=1)

    fig.update_layout(
        title=f"{ticker} · Technical Price Action (Daily OHLC + EMA-21/SMA-50 & RSI)",
        xaxis_rangeslider_visible=False,
        height=460,
    )
    fig.update_yaxes(title_text="Price (₹)", row=1, col=1)
    fig.update_yaxes(title_text="RSI", range=[0, 100], row=2, col=1)

    st.plotly_chart(apply_modern_plotly_theme(fig), width="stretch", config=PLOTLY_CONFIG)


@st.fragment
def _render_stock_screener() -> None:
    from stock_engine import (
        _fetch_stock_raw_data,
        analyze_watchlist,
        format_ticker,
        score_to_rating,
    )
    st.markdown(
        """
        <div class="workspace-header">
          <div>
            <h2 class="workspace-title">Multi-Horizon Equity Engine</h2>
            <p class="workspace-subtitle">Orthogonal screening across Intraday (VWAP / RSI), Short-Term Swing (MACD / ATR), and Long-Term Quality (ROE / 200-SMA).</p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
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
        scan_btn = st.button("Scan Watchlist", key="screener_scan_btn", icon=":material/search:", width="stretch")
    with ctrl_col3:
        st.write("")
        st.write("")
        reset_btn = st.button("Reset Top 10", key="screener_reset_btn", icon=":material/restart_alt:", width="stretch")

    if reset_btn:
        st.session_state["stock_watchlist"] = list(DEFAULT_WATCHLIST)
        st.session_state["scanned_stocks"] = []
        st.toast("Watchlist reset to Top 10 Indian Large-Caps.", icon=":material/restart_alt:")
        st.rerun()

    parsed_tickers = [format_ticker(t.strip()) for t in watchlist_input.split(",") if t.strip()]
    if parsed_tickers:
        st.session_state["stock_watchlist"] = parsed_tickers

    if scan_btn or not st.session_state.get("scanned_stocks"):
        skeleton_placeholder = st.empty()
        with skeleton_placeholder.container():
            render_stock_screener_skeleton()
        st.session_state["scanned_stocks"] = analyze_watchlist(st.session_state["stock_watchlist"])
        skeleton_placeholder.empty()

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
            f"""<div class="stock-kpi-card fv-card-stagger-1">
            <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:6px">
              <div class="stock-kpi-title" style="margin:0">Coverage Universe</div>
              <span class="fv-icon-badge slate">{render_icon("layers", size=14, color="#9CA3AF")}</span>
            </div>
            <div class="stock-kpi-val" style="color:#F3F4F6">{len(scanned)} <span style="font-size:0.8rem;color:#9CA3AF">Stocks</span></div></div>""",
            unsafe_allow_html=True,
        )
    with kpi2:
        st.markdown(
            f"""<div class="stock-kpi-card fv-card-stagger-2">
            <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:6px">
              <div class="stock-kpi-title" style="margin:0">High Conviction</div>
              <span class="fv-icon-badge emerald">{render_icon("trending_up", size=14, color="#34D399")}</span>
            </div>
            <div class="stock-kpi-val" style="color:#34D399">{strong_buys} <span style="font-size:0.8rem;color:#6EE7B7">Strong Buy</span></div></div>""",
            unsafe_allow_html=True,
        )
    with kpi3:
        st.markdown(
            f"""<div class="stock-kpi-card fv-card-stagger-3">
            <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:6px">
              <div class="stock-kpi-title" style="margin:0">Constructive / Buy</div>
              <span class="fv-icon-badge blue">{render_icon("trending_up", size=14, color="#60A5FA")}</span>
            </div>
            <div class="stock-kpi-val" style="color:#60A5FA">{buys} <span style="font-size:0.8rem;color:#93C5FD">Buy</span></div></div>""",
            unsafe_allow_html=True,
        )
    with kpi4:
        st.markdown(
            f"""<div class="stock-kpi-card fv-card-stagger-4">
            <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:6px">
              <div class="stock-kpi-title" style="margin:0">Neutral / Review</div>
              <span class="fv-icon-badge amber">{render_icon("clock", size=14, color="#D4A853")}</span>
            </div>
            <div class="stock-kpi-val" style="color:#D4A853">{holds + max(0, cautions)} <span style="font-size:0.8rem;color:#E6C378">Hold / Review</span></div></div>""",
            unsafe_allow_html=True,
        )

    st.markdown('<p class="section-kicker" style="margin-top:24px">Multi-Horizon Screener Board</p>', unsafe_allow_html=True)

    table_rows = []
    for s in scanned:
        table_rows.append({
            "Ticker": s["ticker"],
            "Company": s["name"],
            "Sector": s["sector"],
            "Price (₹)": s["current_price"],
            "Intraday Score": s["intraday"]["score"],
            "Intraday Rating": s["intraday"]["rating"],
            "Intraday SL / Target": f"{format_inr(s['intraday']['atr_stop_loss'], compact=False)} / {format_inr(s['intraday']['atr_target'], compact=False)}",
            "Swing Score": s["short_term"]["score"],
            "Swing Rating": s["short_term"]["rating"],
            "Swing SL / Target": f"{format_inr(s['short_term']['atr_stop_loss'], compact=False)} / {format_inr(s['short_term']['atr_target'], compact=False)}",
            "Long-Term Score": s["long_term"]["score"],
            "Long-Term Rating": s["long_term"]["rating"],
        })
    df_screener = pd.DataFrame(table_rows)

    st.dataframe(
        df_screener,
        width="stretch",
        hide_index=True,
        column_config={
            "Ticker": st.column_config.TextColumn("Ticker", width="small", help="NSE ticker symbol."),
            "Company": st.column_config.TextColumn("Company", width="medium", help="Corporate issuer title."),
            "Sector": st.column_config.TextColumn("Sector", width="medium", help="Industry sector segment."),
            "Price (₹)": st.column_config.NumberColumn("Price (₹)", format="₹%.2f", help="Last traded price in Indian Rupees."),
            "Intraday Score": st.column_config.ProgressColumn(
                "Intraday Score", min_value=0, max_value=100, format="%.1f",
                help="Intraday momentum score based on VWAP spread, 5m RSI, and volume surge.",
            ),
            "Intraday Rating": st.column_config.TextColumn("Intraday Rating", width="small", help="Session trading stance."),
            "Swing Score": st.column_config.ProgressColumn(
                "Swing (1-12W)", min_value=0, max_value=100, format="%.1f",
                help="Multi-week swing momentum score based on daily MACD, RSI, and 52W high distance.",
            ),
            "Swing Rating": st.column_config.TextColumn("Swing Rating", width="small", help="Multi-week swing stance."),
            "Long-Term Score": st.column_config.ProgressColumn(
                "Long-Term (3-5Y)", min_value=0, max_value=100, format="%.1f",
                help="Structural quality score based on ROE, margin, valuation, and 200-SMA trend.",
            ),
            "Long-Term Rating": st.column_config.TextColumn("Long-Term Rating", width="small", help="Core investment stance."),
        },
    )

    # Multi-Horizon Strategic Positioning Matrix (Plotly)
    st.markdown('<p class="section-kicker" style="margin-top:20px">Horizon Positioning Matrix</p>', unsafe_allow_html=True)
    matrix_fig = go.Figure()

    matrix_fig.add_shape(
        type="rect",
        x0=60, x1=100,
        y0=60, y1=100,
        fillcolor="rgba(212,168,83,0.09)",
        line={"width": 1, "color": "rgba(212,168,83,0.42)"},
        layer="below",
    )
    matrix_fig.add_annotation(
        x=62, y=63,
        text="Institutional Sweet Spot (Momentum + Quality)",
        showarrow=False,
        xanchor="left",
        yanchor="bottom",
        font={"color": "#E6C378", "size": 10.5, "family": "-apple-system, sans-serif"},
    )

    tickers_list = [s["ticker"] for s in scanned]
    display_tickers = [t.replace(".NS", "") for t in tickers_list]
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
            text=display_tickers,
            textposition="top right",
            textfont={"size": 10.5, "color": "#F3F4F6"},
            customdata=hover_texts,
            hovertemplate="%{customdata}<extra></extra>",
            marker={
                "size": [14 + (sc / 100.0) * 12 for sc in intraday_scores],
                "color": swing_scores,
                "colorscale": [[0, "#FB7185"], [0.45, "#D4A853"], [0.72, "#34D399"], [1, "#10B981"]],
                "cmin": 20,
                "cmax": 90,
                "showscale": True,
                "colorbar": {"title": "Swing Score"},
                "line": {"color": "rgba(255,255,255,0.55)", "width": 1.5},
            },
        )
    )

    matrix_fig.add_vline(x=50, line_dash="dash", line_color="rgba(156,163,175,0.4)")
    matrix_fig.add_hline(y=50, line_dash="dash", line_color="rgba(156,163,175,0.4)")
    matrix_fig.update_layout(
        title="Multi-Horizon Strategic Positioning (Swing Momentum vs. Quality)",
        xaxis={"title": "Short-Term Swing Score (1-12W) →", "range": [10, 100]},
        yaxis={"title": "Long-Term Quality Score (3-5Y+) →", "range": [10, 100]},
        height=480,
    )
    st.plotly_chart(apply_modern_plotly_theme(matrix_fig), width="stretch", config=PLOTLY_CONFIG)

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
            <div style="display:flex;align-items:center;justify-content:space-between;padding:12px 18px;border-radius:12px;background:#11141B;border:1px solid rgba(212,168,83,0.22);margin-bottom:16px">
              <div>
                <span style="font-size:1.25rem;font-weight:800;color:#F3F4F6">{html.escape(stock_detail['name'])}</span>
                <span style="color:#9CA3AF;font-size:0.85rem;margin-left:8px">({stock_detail['ticker']}) · {html.escape(stock_detail['sector'])}</span>
              </div>
              <div style="text-align:right">
                <span class="tabular-nums" style="font-size:1.35rem;font-weight:800;color:#D4A853">₹{stock_detail['current_price']:,.2f}</span>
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
                <div class="glass-card fv-card-stagger-1" style="min-height:360px">
                  <div style="display:flex;justify-content:space-between;align-items:center">
                    <div style="display:inline-flex;align-items:center;gap:8px">
                      <span class="fv-icon-badge blue">{render_icon("zap", size=14, color="#60A5FA")}</span>
                      <span style="font-size:0.75rem;font-weight:800;color:#60A5FA;letter-spacing:0.08em;text-transform:uppercase">1. Intraday Engine</span>
                    </div>
                    <span class="rating-pill {intra_rating_class}">{intra['rating']}</span>
                  </div>
                  <div class="score-line" style="margin:12px 0 4px">
                    <span class="score-value">{intra['score']:.1f}</span>
                    <span class="score-max">/ 100</span>
                  </div>
                  <div class="score-bar-track"><div class="score-bar-fill" style="width:{intra['score']:.1f}%"></div></div>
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
                <div class="glass-card fv-card-stagger-2" style="min-height:360px">
                  <div style="display:flex;justify-content:space-between;align-items:center">
                    <div style="display:inline-flex;align-items:center;gap:8px">
                      <span class="fv-icon-badge amber">{render_icon("target", size=14, color="#D4A853")}</span>
                      <span style="font-size:0.75rem;font-weight:800;color:#D4A853;letter-spacing:0.08em;text-transform:uppercase">2. Short-Term Swing (1-12W)</span>
                    </div>
                    <span class="rating-pill {swing_rating_class}">{swing['rating']}</span>
                  </div>
                  <div class="score-line" style="margin:12px 0 4px">
                    <span class="score-value">{swing['score']:.1f}</span>
                    <span class="score-max">/ 100</span>
                  </div>
                  <div class="score-bar-track"><div class="score-bar-fill" style="width:{swing['score']:.1f}%"></div></div>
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
                <div class="glass-card fv-card-stagger-3" style="min-height:360px">
                  <div style="display:flex;justify-content:space-between;align-items:center">
                    <div style="display:inline-flex;align-items:center;gap:8px">
                      <span class="fv-icon-badge emerald">{render_icon("layers", size=14, color="#34D399")}</span>
                      <span style="font-size:0.75rem;font-weight:800;color:#34D399;letter-spacing:0.08em;text-transform:uppercase">3. Long-Term (3-5Y+)</span>
                    </div>
                    <span class="rating-pill {lt_rating_class}">{lt['rating']}</span>
                  </div>
                  <div class="score-line" style="margin:12px 0 4px">
                    <span class="score-value">{lt['score']:.1f}</span>
                    <span class="score-max">/ 100</span>
                  </div>
                  <div class="score-bar-track"><div class="score-bar-fill" style="width:{lt['score']:.1f}%"></div></div>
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

        # Candlestick / VWAP / RSI Technical Chart
        _, df_daily, _, _ = _fetch_stock_raw_data(selected_ticker)
        _render_stock_technical_chart(selected_ticker, df_daily)


@st.fragment
def _render_mf_ratings_workspace(
    rated: pd.DataFrame,
    histories: dict[int, pd.DataFrame],
    weights: dict[str, float],
    peer_pool: list[dict[str, Any]],
) -> None:
    st.markdown(
        """
        <div class="workspace-header">
          <div>
            <h2 class="workspace-title">Mutual Fund Ratings &amp; Peer Analytics</h2>
            <p class="workspace-subtitle">Relative multi-factor percentile ranking with downside protection scoring and 1–5 star distribution.</p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if rated.empty:
        st.info("No funds with at least one year of usable history are available to rate.")
        return

    if len(rated) < 2:
        st.markdown(
            f"""
            <div class="empty-state-card">
              <div class="empty-state-title">At Least 2 Funds Required for Peer-Relative Ranking</div>
              <div class="empty-state-desc">
                FolioVerdict relies on cross-sectional percentile normalization and bell-curve star allocation. 
                Currently, only {len(rated)} eligible fund is in the active comparison pool.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Load Standard Large-Cap Peer Group", key="guardrail_load_peer", icon=":material/tune:"):
            st.session_state["peer_pool"] = get_default_peer_group()
            st.toast("Loaded default large-cap peer pool.", icon=":material/check_circle:")
            st.rerun()
        return

    _render_podium_cards(rated)

    st.markdown('<p class="section-kicker" style="margin-top:24px">Peer Rating Leaderboard</p>', unsafe_allow_html=True)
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
                "Composite Score",
                help="Normalized 0–100 score based on your custom factor weighting.",
                min_value=0,
                max_value=100,
                format="%.1f / 100",
            ),
            "Rating": st.column_config.TextColumn(
                "Rating",
                help="Peer-relative star rating (1 to 5 stars) using Gaussian bell-curve cutoffs.",
                width="small",
            ),
            "3Y Rolling Return": st.column_config.NumberColumn(
                "3Y Rolling Return",
                help="Three-year rolling annualized CAGR across lookback window.",
                format="%.2f %%",
            ),
            "Sharpe Ratio": st.column_config.NumberColumn(
                "Sharpe Ratio",
                help="Annualized excess return per unit of total volatility.",
                format="%.2f",
            ),
            "Sortino Ratio": st.column_config.NumberColumn(
                "Sortino Ratio",
                help="Annualized excess return per unit of downside risk only.",
                format="%.2f",
            ),
            "Max Drawdown": st.column_config.NumberColumn(
                "Max Drawdown",
                help="Maximum observed peak-to-trough drop.",
                format="%.2f %%",
            ),
            "Expense Ratio": st.column_config.NumberColumn(
                "Expense Ratio",
                help="Annual fund total expense ratio (TER) deducted by AMC.",
                format="%.2f %%",
            ),
        },
    )

    st.markdown('<p class="section-kicker" style="margin-top:28px">Deep Visual Analytics</p>', unsafe_allow_html=True)
    chart_view = st.segmented_control(
        "Visual Analytics View",
        options=[
            "Risk-Return Efficiency",
            "Multi-Factor Radar",
            "Growth of ₹10K",
            "Underwater Drawdown",
            "Benchmark Alpha & Beta",
        ],
        default="Risk-Return Efficiency",
        key="mf_analytics_chart_view",
        label_visibility="collapsed",
    )

    st.markdown('<div class="fv-view-enter">', unsafe_allow_html=True)
    if chart_view == "Risk-Return Efficiency":
        _render_efficiency_frontier(rated)
    elif chart_view == "Multi-Factor Radar":
        _render_radar_chart(rated)
    elif chart_view == "Growth of ₹10K":
        _render_growth_chart(peer_pool, histories)
    elif chart_view == "Underwater Drawdown":
        _render_drawdown_chart(peer_pool, histories)
    elif chart_view == "Benchmark Alpha & Beta":
        benchmark_source = st.selectbox(
            "Benchmark Series",
            options=["Nifty 50 (^NSEI)", "Category peer median"],
            key="advanced_benchmark_source",
            help="Choose reference series for alpha, beta, and capture metrics.",
        )
        analytics_rated = _enhance_with_advanced_metrics(
            rated,
            histories,
            peer_pool,
            float(st.session_state["risk_free_rate"]) / 100,
            benchmark_source,
        )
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
        ]].copy().rename(columns={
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
    st.markdown('</div>', unsafe_allow_html=True)


@st.fragment
def _render_simulators_workspace(
    peer_pool: list[dict[str, Any]],
    weights: dict[str, float],
    rf_rate: float,
) -> None:
    st.markdown(
        """
        <div class="workspace-header">
          <div>
            <h2 class="workspace-title">Simulators &amp; Out-of-Sample Backtesting</h2>
            <p class="workspace-subtitle">Exact trading-day SIP wealth compounding, Indian FY 2026–27 FIFO post-tax waterfall, and Star Trap survivorship testing.</p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    sim_view = st.segmented_control(
        "Simulator View",
        options=["SIP Step-Up & FIFO Post-Tax Calculator", "Historical Star Trap Backtester"],
        default="SIP Step-Up & FIFO Post-Tax Calculator",
        key="simulators_sub_toggle",
        label_visibility="collapsed",
    )
    st.markdown('<div class="fv-view-enter">', unsafe_allow_html=True)
    if sim_view == "Historical Star Trap Backtester":
        _render_star_trap_backtester(peer_pool, weights, rf_rate)
    else:
        _render_sip_simulator(peer_pool)
    st.markdown('</div>', unsafe_allow_html=True)


@st.fragment
def _render_regulatory_workspace(
    peer_pool: list[dict[str, Any]],
    rated: pd.DataFrame,
    weights: dict[str, float],
    rf_rate: float,
) -> None:
    _sync_regulatory_peer_data(peer_pool)
    st.markdown(
        """
        <div class="workspace-header">
          <div>
            <h2 class="workspace-title">Regulatory Compliance &amp; Portfolio Overlap</h2>
            <p class="workspace-subtitle">SEBI/AMFI liquidity stress-test simulation, pairwise holdings overlap matrix, and Nifty 50 market regime slicing.</p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    reg_view = st.segmented_control(
        "Regulatory & Overlap View",
        options=["SEBI Liquidity Stress-Test", "Holdings Overlap Heatmap", "Market Regime Slicer"],
        default="SEBI Liquidity Stress-Test",
        key="regulatory_sub_toggle",
        label_visibility="collapsed",
    )
    st.markdown('<div class="fv-view-enter">', unsafe_allow_html=True)
    if reg_view == "Holdings Overlap Heatmap":
        _render_holdings_intelligence(peer_pool)
    elif reg_view == "Market Regime Slicer":
        _render_regime_slicer(peer_pool, rated, weights, rf_rate)
    else:
        _render_liquidity_monitor(peer_pool, rated)
    st.markdown('</div>', unsafe_allow_html=True)


@st.fragment
def _render_metals_workspace(
    peer_pool: list[dict[str, Any]],
    rated: pd.DataFrame,
    histories: dict[int, pd.DataFrame],
    rf_rate: float,
) -> None:
    from metals_engine import (
        analyze_metals,
        compute_diversification_metrics,
        compute_gold_silver_ratio,
        fetch_metals_bundle,
        simulate_metal_allocation,
    )

    st.markdown(
        """
        <div class="workspace-header">
          <div>
            <h2 class="workspace-title">Metals &amp; Commodities Macro Engine</h2>
            <p class="workspace-subtitle">Live global commodity conversion to INR (USDINR=X), Gold-to-Silver Ratio valuation, cross-asset crisis hedges, and equity blend optimization.</p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    metals_view = st.segmented_control(
        "Metals Sub-Workspace",
        options=[
            "Live Screener & Gold-Silver Ratio",
            "Diversification & Equity Crash Hedge",
            "Portfolio Blend Optimizer",
        ],
        default="Live Screener & Gold-Silver Ratio",
        key="metals_sub_toggle",
        label_visibility="collapsed",
    )

    try:
        bundle = fetch_metals_bundle(lookback_years=5)
    except Exception:
        from metals_engine import _build_synthetic_bundle
        bundle = _build_synthetic_bundle()

    st.markdown('<div class="fv-view-enter">', unsafe_allow_html=True)

    if metals_view == "Live Screener & Gold-Silver Ratio":
        lookback_col1, lookback_col2 = st.columns([3, 1])
        with lookback_col2:
            lookback_choice = st.segmented_control(
                "Performance Horizon",
                options=["1Y", "3Y", "5Y"],
                default="3Y",
                key="metals_lookback_choice",
                label_visibility="collapsed",
            )
            if not lookback_choice:
                lookback_choice = "3Y"

        analyzed = analyze_metals(bundle, lookback=lookback_choice, rf_rate=rf_rate)
        gsr = compute_gold_silver_ratio(bundle)

        if analyzed.empty:
            st.info("Commodity price feed is currently synchronizing.")
            st.markdown('</div>', unsafe_allow_html=True)
            return

        gold_row = analyzed.loc[analyzed["Metal"] == "Gold"].iloc[0] if (analyzed["Metal"] == "Gold").any() else analyzed.iloc[0]
        silver_row = analyzed.loc[analyzed["Metal"] == "Silver"].iloc[0] if (analyzed["Metal"] == "Silver").any() else analyzed.iloc[1]

        gold_delta_str, gold_delta_cls = format_delta(gold_row["day_change_pct"], suffix="%")
        silver_delta_str, silver_delta_cls = format_delta(silver_row["day_change_pct"], suffix="%")

        def _pill_class(action: str) -> str:
            if "Strong" in action:
                return "rating-pill-strong-buy"
            elif "Accumulate" in action:
                return "rating-pill-buy"
            elif "Hold" in action:
                return "rating-pill-hold"
            return "rating-pill-sell"

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            st.markdown(
                f"""
                <div class="stock-kpi-card fv-card-stagger-1">
                  <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:6px">
                    <div class="stock-kpi-title" style="margin:0">Gold (INR / 10g)</div>
                    <span class="fv-icon-badge amber">{render_icon("gem", size=14, color="#D4A853")}</span>
                  </div>
                  <div class="stock-kpi-val" style="color:#F3F4F6">{format_inr(gold_row['price_inr'], compact=False)}</div>
                  <div style="display:flex;align-items:center;justify-content:space-between;margin-top:4px">
                    <span class="{gold_delta_cls}" style="font-size:0.75rem">{gold_delta_str}</span>
                    <span class="rating-pill {_pill_class(gold_row['action_signal'])}">{gold_row['action_signal']}</span>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with k2:
            st.markdown(
                f"""
                <div class="stock-kpi-card fv-card-stagger-2">
                  <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:6px">
                    <div class="stock-kpi-title" style="margin:0">Silver (INR / 1kg)</div>
                    <span class="fv-icon-badge slate">{render_icon("gem", size=14, color="#CBD5E1")}</span>
                  </div>
                  <div class="stock-kpi-val" style="color:#F3F4F6">{format_inr(silver_row['price_inr'], compact=False)}</div>
                  <div style="display:flex;align-items:center;justify-content:space-between;margin-top:4px">
                    <span class="{silver_delta_cls}" style="font-size:0.75rem">{silver_delta_str}</span>
                    <span class="rating-pill {_pill_class(silver_row['action_signal'])}">{silver_row['action_signal']}</span>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with k3:
            gsr_val = gsr.get("current_gsr", 80.0)
            gsr_rank = gsr.get("percentile_rank", 50.0)
            gsr_mean = gsr.get("mean_5y_gsr", 75.0)
            gsr_zone = gsr.get("valuation_zone", "Balanced Zone")
            st.markdown(
                f"""
                <div class="stock-kpi-card fv-card-stagger-3">
                  <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:6px">
                    <div class="stock-kpi-title" style="margin:0">Gold-to-Silver Ratio</div>
                    <span class="fv-icon-badge blue">{render_icon("scale", size=14, color="#60A5FA")}</span>
                  </div>
                  <div class="stock-kpi-val" style="color:#60A5FA">{gsr_val:.1f} <span style="font-size:0.78rem;color:#9CA3AF">GSR</span></div>
                  <div style="display:flex;align-items:center;justify-content:space-between;margin-top:4px">
                    <span style="font-size:0.72rem;color:#9CA3AF">{gsr_rank:.0f}th %ile · Mean {gsr_mean:.1f}</span>
                    <span class="rating-pill rating-pill-hold" style="font-size:0.65rem">{gsr_zone.split('(')[0].strip()}</span>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with k4:
            tailwind = gold_row["fx_tailwind"]
            st.markdown(
                f"""
                <div class="stock-kpi-card fv-card-stagger-4">
                  <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:6px">
                    <div class="stock-kpi-title" style="margin:0">INR FX Tailwind ({lookback_choice})</div>
                    <span class="fv-icon-badge emerald">{render_icon("trending_up", size=14, color="#34D399")}</span>
                  </div>
                  <div class="stock-kpi-val" style="color:#34D399">+{tailwind:.2f}% <span style="font-size:0.78rem;color:#6EE7B7">p.a.</span></div>
                  <div style="display:flex;align-items:center;justify-content:space-between;margin-top:4px">
                    <span style="font-size:0.72rem;color:#9CA3AF">INR {gold_row['cagr_inr']:.1f}% vs USD {gold_row['cagr_usd']:.1f}%</span>
                    <span class="rating-pill rating-pill-strong-buy" style="font-size:0.65rem">Rupee Shield</span>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown('<p class="section-kicker" style="margin-top:24px">Multi-Metal Rating Leaderboard</p>', unsafe_allow_html=True)
        table_rows = []
        for _, r in analyzed.iterrows():
            trend_prefix = "▲" if r["trend_regime"] == "Uptrend" else ("▼" if r["trend_regime"] == "Downtrend" else "●")
            table_rows.append({
                "Metal": f"{r['Metal']} ({r['Unit']})",
                "Role": r["Role"],
                "Live Price (INR)": r["price_inr"],
                "Day Delta (%)": r["day_change_pct"],
                f"{lookback_choice} INR CAGR": r["cagr_inr"],
                f"{lookback_choice} USD CAGR": r["cagr_usd"],
                "FX Tailwind": r["fx_tailwind"],
                "Volatility": r["volatility"],
                "Sharpe": r["sharpe"],
                "Max DD": r["max_drawdown"],
                "Nifty Corr": r["nifty_corr"],
                "Trend": f"{trend_prefix} {r['trend_regime']}",
                "Rating Score": r["rating_score"],
                "Action": r["action_signal"],
            })
        leaderboard_df = pd.DataFrame(table_rows)

        st.dataframe(
            leaderboard_df,
            width="stretch",
            hide_index=True,
            column_config={
                "Metal": st.column_config.TextColumn("Metal Universe", width="medium"),
                "Role": st.column_config.TextColumn("Macro Role", width="medium"),
                "Live Price (INR)": st.column_config.NumberColumn(format="₹%.2f"),
                "Day Delta (%)": st.column_config.NumberColumn(format="%+.2f %%"),
                f"{lookback_choice} INR CAGR": st.column_config.NumberColumn(format="%.2f %%"),
                f"{lookback_choice} USD CAGR": st.column_config.NumberColumn(format="%.2f %%"),
                "FX Tailwind": st.column_config.NumberColumn(format="%+.2f %%", help="Annualized return amplifier from USD/INR depreciation."),
                "Volatility": st.column_config.NumberColumn(format="%.2f %%"),
                "Sharpe": st.column_config.NumberColumn(format="%.2f"),
                "Max DD": st.column_config.NumberColumn(format="%.2f %%"),
                "Nifty Corr": st.column_config.NumberColumn(format="%.2f", help="Daily correlation with Nifty 50 benchmark."),
                "Trend": st.column_config.TextColumn("Trend Regime", width="small"),
                "Rating Score": st.column_config.ProgressColumn(
                    "Investment Score",
                    min_value=0,
                    max_value=100,
                    format="%.1f / 100",
                    help="Multi-factor score: Trend (35%), Sharpe (30%), RSI Valuation (20%), Equity Diversification (15%).",
                ),
                "Action": st.column_config.TextColumn("Action Signal", width="small"),
            },
        )

        st.markdown('<p class="section-kicker" style="margin-top:24px">Commodity Visual Diagnostics</p>', unsafe_allow_html=True)
        chart_choice = st.segmented_control(
            "Commodity Chart View",
            options=[
                "Gold-to-Silver Ratio Band",
                "USD vs. INR Currency Hedge",
                "NSE Metal ETF Trackers",
            ],
            default="Gold-to-Silver Ratio Band",
            key="metals_chart_choice",
            label_visibility="collapsed",
        )

        if chart_choice == "Gold-to-Silver Ratio Band":
            gsr_series = gsr.get("gsr_series", pd.Series(dtype=float))
            if not gsr_series.empty:
                gsr_plot = downsample_series(gsr_series.reset_index().rename(columns={"index": "date", 0: "gsr"}), max_points=300)
                fig_gsr = go.Figure()
                fig_gsr.add_trace(
                    go.Scatter(
                        x=gsr_plot["date"],
                        y=gsr_plot["gsr"],
                        mode="lines",
                        name="Gold-to-Silver Ratio (GSR)",
                        line={"color": "#60A5FA", "width": 2.5, "shape": "spline"},
                        hovertemplate="<b>GSR</b>: %{y:.2f}<br>Date: %{x|%d %b %Y}<extra></extra>",
                    )
                )
                min_y = min(50.0, float(gsr_plot["gsr"].min()) - 5)
                max_y = max(100.0, float(gsr_plot["gsr"].max()) + 5)
                fig_gsr.add_hrect(
                    y0=85.0, y1=max_y,
                    fillcolor="rgba(52, 211, 153, 0.10)", line_width=0, layer="below",
                    annotation_text="Silver Deep Value Zone (> 85)", annotation_position="top left",
                    annotation_font={"color": "#34D399", "size": 10},
                )
                fig_gsr.add_hrect(
                    y0=min_y, y1=65.0,
                    fillcolor="rgba(212, 168, 83, 0.12)", line_width=0, layer="below",
                    annotation_text="Gold Favored Zone (< 65)", annotation_position="bottom left",
                    annotation_font={"color": "#E6C378", "size": 10},
                )
                fig_gsr.add_hline(y=75.0, line_dash="dash", line_color="rgba(156, 163, 175, 0.4)", annotation_text="Historical Median ~75")
                fig_gsr.add_hline(y=gsr["current_gsr"], line_dash="dot", line_color="#D4A853", annotation_text=f"Current: {gsr['current_gsr']:.1f}")
                fig_gsr.update_layout(
                    title=f"Gold-to-Silver Ratio Valuation Horizon · {gsr.get('valuation_zone', '')}",
                    xaxis_title="Date",
                    yaxis_title="Ratio (Gold USD / Silver USD)",
                    height=450,
                )
                st.plotly_chart(apply_modern_plotly_theme(fig_gsr), width="stretch", config=PLOTLY_CONFIG)

        elif chart_choice == "USD vs. INR Currency Hedge":
            fig_fx = go.Figure()
            fig_fx.add_trace(go.Bar(x=analyzed["Metal"], y=analyzed["cagr_usd"], name=f"{lookback_choice} USD CAGR (%)", marker_color="#60A5FA"))
            fig_fx.add_trace(go.Bar(x=analyzed["Metal"], y=analyzed["cagr_inr"], name=f"{lookback_choice} INR CAGR (%)", marker_color="#D4A853"))
            fig_fx.update_layout(
                title=f"USD vs. INR Compounded Returns ({lookback_choice} Lookback) · Rupee Depreciation Tailwind",
                barmode="group",
                xaxis_title="Commodity",
                yaxis_title="CAGR (%)",
                height=450,
            )
            st.plotly_chart(apply_modern_plotly_theme(fig_fx), width="stretch", config=PLOTLY_CONFIG)

        elif chart_choice == "NSE Metal ETF Trackers":
            etf_prices = bundle["etf_prices"]
            if not etf_prices.empty:
                fig_etf = go.Figure()
                palette = ["#D4A853", "#CBD5E1", "#60A5FA"]
                for idx, col in enumerate(etf_prices.columns):
                    s = etf_prices[col].dropna()
                    if s.empty:
                        continue
                    rebased = (s / s.iloc[0]) * 10_000
                    rebased_plot = downsample_series(rebased.reset_index().rename(columns={"index": "date", col: "val"}), max_points=300)
                    fig_etf.add_trace(
                        go.Scatter(
                            x=rebased_plot["date"],
                            y=rebased_plot["val"],
                            mode="lines",
                            name=col.replace(".NS", ""),
                            line={"color": palette[idx % len(palette)], "width": 2.5, "shape": "spline"},
                            hovertemplate=f"<b>{col.replace('.NS', '')}</b><br>Value: ₹%{{y:,.0f}}<extra></extra>",
                        )
                    )
                fig_etf.update_layout(
                    title="NSE Metal ETF Growth of ₹10,000 (INR Native Liquidity)",
                    xaxis_title="Date",
                    yaxis_title="Corpus Value (₹)",
                    height=450,
                )
                st.plotly_chart(apply_modern_plotly_theme(fig_etf), width="stretch", config=PLOTLY_CONFIG)

    elif metals_view == "Diversification & Equity Crash Hedge":
        # Pull top mutual fund if available
        top_mf_series = None
        top_mf_name = "Top Mutual Fund"
        if not rated.empty:
            top_code = int(rated.iloc[0]["scheme_code"])
            top_mf_name = _clean_scheme_name(str(rated.iloc[0]["scheme_name"]), max_chars=22)
            mf_hist = histories.get(top_code)
            if mf_hist is not None and not mf_hist.empty:
                top_mf_series = mf_hist.set_index("date")["nav"]

        div = compute_diversification_metrics(bundle, mf_nav_series=top_mf_series)
        corr_matrix = div["correlation_matrix"]
        crash_alpha = div["crash_alpha"]

        st.markdown('<p class="section-kicker">Cross-Asset Correlation Heatmap</p>', unsafe_allow_html=True)
        if not corr_matrix.empty:
            fig_corr = go.Figure(
                go.Heatmap(
                    z=corr_matrix.to_numpy(),
                    x=corr_matrix.columns,
                    y=corr_matrix.index,
                    text=np.round(corr_matrix.to_numpy(), 2),
                    texttemplate="%{text:.2f}",
                    zmin=-1.0,
                    zmax=1.0,
                    colorscale=[
                        [0.0, "#34D399"],
                        [0.35, "#065F46"],
                        [0.5, "#11141B"],
                        [0.75, "#D4A853"],
                        [1.0, "#FB7185"],
                    ],
                    colorbar={"title": "Correlation"},
                    hovertemplate="%{y} vs %{x}: %{z:.2f}<extra></extra>",
                )
            )
            fig_corr.update_layout(
                title="Cross-Asset Daily Return Correlation (Emerald Indicates Negative / Uncorrelated Hedge)",
                height=450,
            )
            st.plotly_chart(apply_modern_plotly_theme(fig_corr), width="stretch", config=PLOTLY_CONFIG)

        st.markdown('<p class="section-kicker" style="margin-top:24px">Equity Crash Shield Analysis</p>', unsafe_allow_html=True)
        if crash_alpha:
            crash_df = pd.DataFrame(list(crash_alpha.items()), columns=["Asset", "Avg_Return"]).sort_values("Avg_Return", ascending=True)
            colors = ["#34D399" if ret > 0 else "#FB7185" for ret in crash_df["Avg_Return"]]
            fig_crash = go.Figure(
                go.Bar(
                    y=crash_df["Asset"],
                    x=crash_df["Avg_Return"],
                    orientation="h",
                    marker_color=colors,
                    text=[f"{val:+.2f}%" for val in crash_df["Avg_Return"]],
                    textposition="auto",
                    hovertemplate="<b>%{y}</b><br>Average Return in Crash Months: %{x:+.2f}%<extra></extra>",
                )
            )
            fig_crash.add_vline(x=0.0, line_dash="dash", line_color="rgba(156, 163, 175, 0.5)")
            fig_crash.update_layout(
                title="Average Monthly Return During Nifty 50 Crash Months (Nifty < -2%) · Safe Haven vs. Cyclical Drag",
                xaxis_title="Average Return in Nifty Crash Months (%)",
                height=420,
            )
            st.plotly_chart(apply_modern_plotly_theme(fig_crash), width="stretch", config=PLOTLY_CONFIG)

            n_crash_months = len(div.get("crash_months", []))
            st.caption(
                f"Historical test across {n_crash_months} calendar months where Nifty 50 declined by more than -2.0%. "
                "Assets with positive returns (emerald) acted as genuine safe-haven crisis shock absorbers, "
                "while assets with negative returns (rose) exhibited pro-cyclical industrial drawdown."
            )

    elif metals_view == "Portfolio Blend Optimizer":
        st.markdown('<p class="section-kicker">Multi-Asset Allocation Architecture</p>', unsafe_allow_html=True)

        eq_options = ["Nifty 50 (^NSEI)"]
        code_to_name = {}
        for fund in peer_pool:
            code = int(fund["scheme_code"])
            label = f"{fund['scheme_name']} ({code})"
            eq_options.append(label)
            code_to_name[label] = code

        ctrl_col1, ctrl_col2 = st.columns([2, 1])
        with ctrl_col1:
            selected_eq_label = st.selectbox(
                "Core Equity Asset Base",
                options=eq_options,
                index=0,
                key="metals_blend_eq_base",
                help="Select either Nifty 50 index or a fund from your active mutual fund pool.",
            )
        with ctrl_col2:
            st.write("")
            st.write("")
            rebalance_toggle = st.toggle("Rebalance Annually", value=True, key="metals_blend_rebal")

        slider_col1, slider_col2, slider_col3 = st.columns(3)
        with slider_col1:
            gold_w = st.slider("Gold % (Safe Haven)", min_value=0, max_value=50, value=15, step=1, key="metals_gold_w")
        with slider_col2:
            silver_w = st.slider("Silver % (Monetary-Industrial)", min_value=0, max_value=30, value=5, step=1, key="metals_silver_w")
        with slider_col3:
            ind_w = st.slider("Copper / Platinum % (Macro)", min_value=0, max_value=20, value=0, step=1, key="metals_ind_w")

        equity_w = max(0, 100 - gold_w - silver_w - ind_w)
        st.caption(f"Portfolio Weights: **Equity: {equity_w}%** · **Gold: {gold_w}%** · **Silver: {silver_w}%** · **Industrial: {ind_w}%** (Total: 100%)")

        # Extract selected equity series
        selected_mf_nav = None
        if selected_eq_label != "Nifty 50 (^NSEI)":
            c = code_to_name.get(selected_eq_label)
            if c and c in histories and not histories[c].empty:
                selected_mf_nav = histories[c].set_index("date")["nav"]

        sim = simulate_metal_allocation(
            bundle,
            equity_weight=float(equity_w),
            gold_weight=float(gold_w),
            silver_weight=float(silver_w),
            industrial_weight=float(ind_w),
            rebalance=rebalance_toggle,
            mf_nav_series=selected_mf_nav,
            rf_rate=rf_rate,
        )

        b_stats = sim["baseline"]
        d_stats = sim["blend"]
        delta = sim["delta"]

        kpi1, kpi2, kpi3, kpi4 = st.columns(4)
        cagr_d_str, cagr_d_cls = format_delta(delta["cagr"], suffix="%")
        vol_d_str, vol_d_cls = format_delta(delta["vol"], suffix="%")
        sharpe_d_str, sharpe_d_cls = format_delta(delta["sharpe"], suffix="")
        dd_cushion = abs(delta["max_dd"]) if delta["max_dd"] > 0 else -abs(delta["max_dd"])
        dd_d_str, dd_d_cls = format_delta(dd_cushion, suffix="% pts")

        with kpi1:
            st.markdown(
                f"""
                <div class="stock-kpi-card fv-card-stagger-1">
                  <div class="stock-kpi-title">Portfolio CAGR</div>
                  <div class="stock-kpi-val" style="color:#F3F4F6">{d_stats['cagr']:.2f}%</div>
                  <div class="{cagr_d_cls}" style="font-size:0.75rem;margin-top:4px">{cagr_d_str} vs Baseline</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with kpi2:
            st.markdown(
                f"""
                <div class="stock-kpi-card fv-card-stagger-2">
                  <div class="stock-kpi-title">Annualized Volatility</div>
                  <div class="stock-kpi-val" style="color:#60A5FA">{d_stats['vol']:.2f}%</div>
                  <div class="{vol_d_cls}" style="font-size:0.75rem;margin-top:4px">{vol_d_str} vs Baseline</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with kpi3:
            st.markdown(
                f"""
                <div class="stock-kpi-card fv-card-stagger-3">
                  <div class="stock-kpi-title">Sharpe Ratio</div>
                  <div class="stock-kpi-val" style="color:#D4A853">{d_stats['sharpe']:.2f}</div>
                  <div class="{sharpe_d_cls}" style="font-size:0.75rem;margin-top:4px">{sharpe_d_str} vs Baseline</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with kpi4:
            st.markdown(
                f"""
                <div class="stock-kpi-card fv-card-stagger-4">
                  <div class="stock-kpi-title">Max Drawdown Cushion</div>
                  <div class="stock-kpi-val" style="color:#FDA4AF">{d_stats['max_dd']:.2f}%</div>
                  <div class="{dd_d_cls}" style="font-size:0.75rem;margin-top:4px">{dd_d_str} Saved</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown('<p class="section-kicker" style="margin-top:24px">Wealth Trajectory &amp; Underwater Drawdown Horizon</p>', unsafe_allow_html=True)
        g_base = downsample_series(sim["growth_baseline"], max_points=300)
        g_blend = downsample_series(sim["growth_blend"], max_points=300)
        dd_base = downsample_series(sim["drawdown_baseline"], max_points=300)
        dd_blend = downsample_series(sim["drawdown_blend"], max_points=300)

        fig_sim = make_subplots(
            rows=2, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.06,
            row_heights=[0.68, 0.32],
        )
        fig_sim.add_trace(
            go.Scatter(
                x=g_base["date"],
                y=g_base["value"],
                mode="lines",
                name="100% Equity Baseline",
                line={"color": "#94A3B8", "width": 2, "dash": "dash"},
                hovertemplate="Baseline: ₹%{y:.1f}<extra></extra>",
            ),
            row=1, col=1,
        )
        fig_sim.add_trace(
            go.Scatter(
                x=g_blend["date"],
                y=g_blend["value"],
                mode="lines",
                name="Diversified Equity + Metals Blend",
                line={"color": "#D4A853", "width": 2.8, "shape": "spline"},
                fill="tozeroy",
                fillcolor="rgba(212, 168, 83, 0.09)",
                hovertemplate="Blend: ₹%{y:.1f}<extra></extra>",
            ),
            row=1, col=1,
        )
        fig_sim.add_trace(
            go.Scatter(
                x=dd_base["date"],
                y=dd_base["drawdown"],
                mode="lines",
                name="Equity Drawdown (%)",
                line={"color": "#94A3B8", "width": 1.5, "dash": "dash"},
                hovertemplate="Baseline DD: %{y:.2f}%<extra></extra>",
            ),
            row=2, col=1,
        )
        fig_sim.add_trace(
            go.Scatter(
                x=dd_blend["date"],
                y=dd_blend["drawdown"],
                mode="lines",
                name="Blend Drawdown (%)",
                line={"color": "#FB7185", "width": 2, "shape": "spline"},
                fill="tozeroy",
                fillcolor="rgba(251, 113, 133, 0.10)",
                hovertemplate="Blend DD: %{y:.2f}%<extra></extra>",
            ),
            row=2, col=1,
        )
        fig_sim.update_layout(
            title="Equity vs. Multi-Asset Metal Allocation Growth & Drawdown Overlay",
            height=520,
        )
        st.plotly_chart(apply_modern_plotly_theme(fig_sim), width="stretch", config=PLOTLY_CONFIG)

        with st.expander("Indian Metal Investment & Tax Guide (FY 2026–27)", expanded=False, icon=":material/info:"):
            st.markdown(
                """
                | Investment Vehicle | Minimum Holding Period for LTCG | Capital Gains Tax Rate (FY 2026–27) | Goods & Services Tax (GST) | Demat / Storage Friction | Liquidity & Ease |
                | :--- | :--- | :--- | :--- | :--- | :--- |
                | **Listed Gold / Silver ETFs** | **12 Months** | **12.5% flat** (no indexation, no ₹1.25L exemption) | **Zero (0%)** | Zero locker charges; AMC TER ~0.35–0.55% | T+1 standard equity market execution on NSE/BSE |
                | **Metal Mutual Fund FoFs** | **24 Months** | **12.5% flat** (treated as unlisted/fund-of-funds) | **Zero (0%)** | Underlying ETF TER + FoF TER (0.1–0.3%) | Daily NAV buy/redeem via AMC |
                | **Physical Bullion (Coins/Bars)** | **24 Months** | **12.5% flat** | **3.0% GST** on purchase + making spread | Bank locker charges + purity verification spread | Physical dealer discount (2–5% bid-ask spread) |
                | **Sovereign Gold Bonds (SGB)** | **8 Years to Maturity** | **0.0% (Exempt)** if held to 8Y RBI redemption | **Zero (0%)** | Nil; earns +2.50% annual coupon | Secondary market trading subject to liquidity discount |
                """
            )

    st.markdown('</div>', unsafe_allow_html=True)


@st.fragment
def _render_portfolio_audit_workspace(
    weights: dict[str, float],
    rf_rate: float,
) -> None:
    """Institutional Portfolio Audit workspace with multi-broker ingestion, parallel rating, and restructuring engine."""
    from portfolio_auditor import (
        ALLOCATION_TEMPLATES,
        audit_and_rate_portfolio,
        compute_before_after_projections,
        generate_restructure_plan,
        get_sample_portfolio,
        parse_broker_files,
    )

    st.markdown(
        """
        <div class="workspace-header">
          <div>
            <h2 class="workspace-title">Portfolio Audit &amp; Multi-Broker Restructuring Engine</h2>
            <p class="workspace-subtitle">Multi-broker statement ingestion (Zerodha Kite/Console/Coin, Groww), parallel institutional ratings across Equities and Mutual Funds, concentration risk X-ray, and FY 2026–27 tax-optimized rebalancing.</p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --- Ingestion & Control Panel ---
    up_c1, up_c2, up_c3 = st.columns([2.6, 1.4, 0.9])
    with up_c1:
        uploaded_files = st.file_uploader(
            "Upload Zerodha (Kite / Console / Coin) or Groww Holdings (.xlsx / .csv)",
            type=["xlsx", "xls", "csv"],
            accept_multiple_files=True,
            key="portfolio_file_uploader",
            label_visibility="collapsed",
            help="Upload one or multiple broker statements simultaneously. Zero hardcoded skiprows.",
        )
    with up_c2:
        if st.button(
            "Load Sample Zerodha / Groww Portfolio",
            key="load_sample_portfolio_btn",
            icon=":material/play_arrow:",
            width="stretch",
            help="Load realistic 11-asset sample portfolio (6 NSE stocks, 4 MFs with 1 Regular plan fee leak, 1 Gold ETF).",
        ):
            st.session_state["audited_raw_holdings"] = get_sample_portfolio()
            st.session_state["portfolio_audit_res"] = None
            st.toast("Loaded sample Zerodha + Groww portfolio.", icon=":material/check_circle:")
            st.rerun()
    with up_c3:
        if st.session_state.get("audited_raw_holdings") is not None and not st.session_state["audited_raw_holdings"].empty:
            if st.button("Clear Data", key="clear_portfolio_btn", icon=":material/delete_sweep:", width="stretch"):
                st.session_state["audited_raw_holdings"] = None
                st.session_state["portfolio_audit_res"] = None
                st.toast("Cleared portfolio data.", icon=":material/info:")
                st.rerun()

    st.markdown(
        f'<div style="margin-top:-6px;margin-bottom:14px;display:flex;align-items:center;gap:6px;color:#9ca3af;font-size:0.75rem;">'
        f'{render_icon("shield_check", size=13, color="#D4A853")}'
        f'<span>Processed 100% locally in session memory — no portfolio data is stored externally.</span></div>',
        unsafe_allow_html=True,
    )

    # Process newly uploaded files
    if uploaded_files:
        uploader_sig = "_".join(getattr(f, "name", str(idx)) for idx, f in enumerate(uploaded_files))
        if st.session_state.get("_last_uploaded_portfolio_sig") != uploader_sig:
            parsed_df = parse_broker_files(uploaded_files)
            if not parsed_df.empty:
                st.session_state["audited_raw_holdings"] = parsed_df
                st.session_state["portfolio_audit_res"] = None
                st.session_state["_last_uploaded_portfolio_sig"] = uploader_sig
                st.toast(f"Successfully parsed {len(parsed_df)} holdings from {len(uploaded_files)} statement file(s).", icon=":material/check_circle:")
                st.rerun()
            else:
                st.warning("Could not identify recognized broker statement headers in the uploaded file(s). Please verify the file format.", icon=":material/warning:")

    raw_holdings = st.session_state.get("audited_raw_holdings")
    if raw_holdings is None or raw_holdings.empty:
        st.info(
            "Upload your Zerodha Console / Kite / Coin or Groww statement (.xlsx or .csv) above, or click 'Load Sample Zerodha / Groww Portfolio' to test the full audit and restructuring engine in 1 click.",
            icon=":material/account_balance_wallet:",
        )
        return

    # Collapsible Editor
    with st.expander("Review & Edit Parsed Holdings / Fix Unmatched Tickers", icon=":material/edit_note:", expanded=False):
        st.caption("Verify parsed holdings or edit tickers / scheme codes if needed before running the audit:")
        edited_holdings = st.data_editor(
            raw_holdings,
            width="stretch",
            num_rows="dynamic",
            key="audit_raw_holdings_data_editor",
            column_config={
                "portfolio_weight_pct": st.column_config.NumberColumn("Weight (%)", format="%.2f%%"),
                "current_value": st.column_config.NumberColumn("Current Value (₹)", format="₹%.2f"),
                "invested_value": st.column_config.NumberColumn("Invested Value (₹)", format="₹%.2f"),
                "unrealized_pnl": st.column_config.NumberColumn("P&L (₹)", format="₹%.2f"),
                "unrealized_pnl_pct": st.column_config.NumberColumn("P&L (%)", format="%.2f%%"),
            },
        )
        if not edited_holdings.equals(raw_holdings):
            st.session_state["audited_raw_holdings"] = edited_holdings
            st.session_state["portfolio_audit_res"] = None

    # Parallel live rating resolution
    audit_res = st.session_state.get("portfolio_audit_res")
    if audit_res is None or audit_res.get("rated_holdings") is None or audit_res["rated_holdings"].empty:
        with st.spinner("Analyzing holdings across NSE equities and AMFI mutual funds in parallel..."):
            audit_res = audit_and_rate_portfolio(raw_holdings, weights=weights, rf_rate=rf_rate, max_workers=8)
            st.session_state["portfolio_audit_res"] = audit_res

    rated_df = audit_res["rated_holdings"]
    telemetry = audit_res["telemetry"]
    risk_prof = st.session_state.get("risk_profile", "Balanced")
    if risk_prof == "Custom":
        risk_prof = "Balanced"

    restructure_plan = generate_restructure_plan(rated_df, risk_profile=risk_prof)
    projections = compute_before_after_projections(rated_df, restructure_plan)

    # 3 Progressive Disclosure Sub-Views
    audit_sub_view = st.segmented_control(
        "Audit Sub-View",
        options=[
            "Portfolio Health & Rated Holdings",
            "Allocation, Sector & Risk X-Ray",
            "Restructure Action Plan & Rebalance Sheet",
        ],
        default="Portfolio Health & Rated Holdings",
        key="portfolio_audit_sub_view_toggle",
        label_visibility="collapsed",
    )
    if not audit_sub_view:
        audit_sub_view = "Portfolio Health & Rated Holdings"

    st.markdown('<div class="fv-view-enter">', unsafe_allow_html=True)

    # =========================================================================
    # Sub-View 1: Portfolio Health & Rated Holdings
    # =========================================================================
    if audit_sub_view == "Portfolio Health & Rated Holdings":
        pnl_delta, _ = format_delta(telemetry["total_pnl_pct"], suffix="%")
        card1 = _sip_summary_card(
            "Total Portfolio Value",
            format_inr(telemetry["total_value"], compact=False),
            f"Net P&L: {format_inr(telemetry['total_pnl'], compact=False)} ({pnl_delta})",
            "#34D399" if telemetry["total_pnl"] >= 0 else "#FB7185",
            badge=f"{telemetry['holding_count']} Active Holdings",
            stagger_idx=1,
            icon_name="briefcase",
        )

        score_val = telemetry["weighted_score"]
        score_accent = "#D4A853" if score_val >= 70 else ("#60A5FA" if score_val >= 60 else ("#FBBF24" if score_val >= 50 else "#FB7185"))
        score_tier = "● Institutional Grade" if score_val >= 70 else ("● Balanced Quality" if score_val >= 55 else "● Restructure Advised")
        card2 = _sip_summary_card(
            "FolioVerdict Health Score",
            f"{score_val:.1f} / 100",
            f"Telemetry: {score_tier}",
            score_accent,
            badge="Parallel Multi-Factor Rating",
            stagger_idx=2,
            icon_name="activity",
        )

        critical_items = len(restructure_plan[restructure_plan["verdict"].isin(["SWITCH TO DIRECT", "EXIT / REPLACE", "TRIM"])])
        crit_accent = "#D4A853" if critical_items > 0 else "#34D399"
        card3 = _sip_summary_card(
            "Action Items Flagged",
            f"{critical_items} Positions",
            "Exit / Trim / Switch to Direct",
            crit_accent,
            badge=f"{len(telemetry['flags'])} Diagnostic Alerts" if telemetry["flags"] else "Zero Tail-Risk Breaches",
            stagger_idx=3,
            icon_name="alert_triangle",
        )

        fee_leak = telemetry["annual_fee_leak"]
        fee_accent = "#FB7185" if fee_leak > 0 else "#34D399"
        card4 = _sip_summary_card(
            "Annual Fee Leak Detected",
            f"{format_inr(fee_leak, compact=False)}/yr" if fee_leak > 0 else "₹0/yr",
            "Regular Plan TER Commission Drag" if fee_leak > 0 else "All Direct / ETF Plans (Zero Drag)",
            fee_accent,
            badge="Actionable Alpha Release" if fee_leak > 0 else "Optimal Low Cost",
            stagger_idx=4,
            icon_name="percent",
        )

        kpi_c1, kpi_c2, kpi_c3, kpi_c4 = st.columns(4)
        with kpi_c1: st.markdown(card1, unsafe_allow_html=True)
        with kpi_c2: st.markdown(card2, unsafe_allow_html=True)
        with kpi_c3: st.markdown(card3, unsafe_allow_html=True)
        with kpi_c4: st.markdown(card4, unsafe_allow_html=True)

        st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)

        # Filter and Rated Holdings Table
        tbl_h1, tbl_h2 = st.columns([3, 1.2])
        with tbl_h1:
            st.markdown('<p class="section-kicker">Unified Asset Ledger</p>', unsafe_allow_html=True)
            st.markdown('<h3 style="margin-top:-6px;font-size:1.15rem;font-weight:700;color:#F3F4F6">Rated Multi-Broker Holdings</h3>', unsafe_allow_html=True)
        with tbl_h2:
            tbl_filter = st.segmented_control(
                "Table Filter",
                options=["All", "Equities", "Mutual Funds", "ETFs", "Action Required"],
                default="All",
                key="audit_table_filter_toggle",
                label_visibility="collapsed",
            )
            if not tbl_filter:
                tbl_filter = "All"

        # Build table view
        display_df = rated_df.copy()
        # Merge action verdict from restructure plan
        if not restructure_plan.empty:
            verdict_map = dict(zip(restructure_plan["holding"], restructure_plan["verdict"]))
            display_df["Recommended Action"] = display_df["symbol_or_scheme"].map(verdict_map).fillna("HOLD / CORE")
        else:
            display_df["Recommended Action"] = "HOLD / CORE"

        if tbl_filter == "Equities":
            display_df = display_df[display_df["asset_class"] == "Equity"]
        elif tbl_filter == "Mutual Funds":
            display_df = display_df[display_df["asset_class"] == "Mutual Fund"]
        elif tbl_filter == "ETFs":
            display_df = display_df[display_df["asset_class"].str.contains("ETF")]
        elif tbl_filter == "Action Required":
            display_df = display_df[display_df["Recommended Action"].isin(["SWITCH TO DIRECT", "EXIT / REPLACE", "TRIM", "CONSOLIDATE (TAIL)"])]

        # Prepare polished columns
        display_df["Net P&L (%)"] = display_df["unrealized_pnl_pct"].apply(
            lambda v: f"▲ +{v:.2f}%" if v > 0 else (f"▼ {v:.2f}%" if v < 0 else "0.00%")
        )
        display_df["P&L (₹)"] = display_df["unrealized_pnl"].apply(lambda v: format_inr(v, compact=False))

        table_cols = [
            "raw_name", "symbol_or_scheme", "asset_class", "plan_type",
            "portfolio_weight_pct", "current_value", "Net P&L (%)", "P&L (₹)",
            "rating_label", "quality_score", "Recommended Action"
        ]
        cols_to_show = [c for c in table_cols if c in display_df.columns]
        view_table = display_df[cols_to_show].rename(columns={
            "raw_name": "Asset Name",
            "symbol_or_scheme": "Symbol / Code",
            "asset_class": "Class",
            "plan_type": "Plan",
            "portfolio_weight_pct": "Weight (%)",
            "current_value": "Current Value (₹)",
            "rating_label": "FolioVerdict Rating",
            "quality_score": "Score (0-100)",
        })

        st.dataframe(
            view_table,
            width="stretch",
            hide_index=True,
            column_config={
                "Weight (%)": st.column_config.NumberColumn("Weight (%)", format="%.2f%%"),
                "Current Value (₹)": st.column_config.NumberColumn("Current Value (₹)", format="₹%,.2f"),
                "Score (0-100)": st.column_config.ProgressColumn(
                    "Score (0-100)",
                    min_value=0.0,
                    max_value=100.0,
                    format="%.1f",
                ),
            },
        )

    # =========================================================================
    # Sub-View 2: Allocation, Sector & Risk X-Ray
    # =========================================================================
    elif audit_sub_view == "Allocation, Sector & Risk X-Ray":
        target_template = ALLOCATION_TEMPLATES.get(risk_prof, ALLOCATION_TEMPLATES["Balanced"])

        xray_c1, xray_c2 = st.columns([1, 1])

        # Chart A: Current vs Target Asset Allocation Grouped Bar Chart
        with xray_c1:
            st.markdown('<p class="section-kicker">Asset Split vs Policy</p>', unsafe_allow_html=True)
            st.markdown(f'<h3 style="margin-top:-6px;font-size:1.15rem;font-weight:700;color:#F3F4F6">Allocation Benchmark ({risk_prof} Profile)</h3>', unsafe_allow_html=True)

            categories = ["Direct Equities", "Equity Mutual Funds", "Debt/Cash", "Gold & Silver"]
            current_vals = [
                telemetry["allocations"].get("Direct Equities", 0.0),
                telemetry["allocations"].get("Equity Mutual Funds", 0.0),
                telemetry["allocations"].get("Debt/Cash", 0.0),
                telemetry["allocations"].get("Gold & Silver", 0.0),
            ]
            target_vals = [
                target_template.get("Direct Equities", 35.0),
                target_template.get("Equity Mutual Funds", 45.0),
                target_template.get("Debt/Cash", 10.0),
                target_template.get("Gold & Silver", 10.0),
            ]

            fig_alloc = go.Figure()
            fig_alloc.add_trace(go.Bar(
                x=categories,
                y=current_vals,
                name="Current Portfolio (%)",
                marker_color="#D4A853",
                text=[f"{v:.1f}%" for v in current_vals],
                textposition="auto",
                hovertemplate="Current %{x}: %{y:.1f}%<extra></extra>",
            ))
            fig_alloc.add_trace(go.Bar(
                x=categories,
                y=target_vals,
                name=f"Target ({risk_prof}) (%)",
                marker_color="#60A5FA",
                text=[f"{v:.1f}%" for v in target_vals],
                textposition="auto",
                hovertemplate="Target %{x}: %{y:.1f}%<extra></extra>",
            ))
            fig_alloc.update_layout(
                barmode="group",
                height=340,
                yaxis={"title": "Portfolio Weight (%)", "ticksuffix": "%", "range": [0, max(max(current_vals), max(target_vals)) + 12]},
            )
            apply_modern_plotly_theme(fig_alloc)
            st.plotly_chart(fig_alloc, width="stretch", config=PLOTLY_CONFIG)

        # Chart B: Holding Concentration & Quality Matrix (Bubble Scatter)
        with xray_c2:
            st.markdown('<p class="section-kicker">Risk-Quality Matrix</p>', unsafe_allow_html=True)
            st.markdown('<h3 style="margin-top:-6px;font-size:1.15rem;font-weight:700;color:#F3F4F6">Concentration vs Quality Diagnostics</h3>', unsafe_allow_html=True)

            scatter_df = rated_df.copy()
            if not restructure_plan.empty:
                verdict_map = dict(zip(restructure_plan["holding"], restructure_plan["verdict"]))
                scatter_df["action_verdict"] = scatter_df["symbol_or_scheme"].map(verdict_map).fillna("HOLD / CORE")
            else:
                scatter_df["action_verdict"] = "HOLD / CORE"

            color_map = {
                "HOLD / CORE": "#34D399",
                "ACCUMULATE": "#60A5FA",
                "SWITCH TO DIRECT": "#D4A853",
                "TRIM": "#F59E0B",
                "CONSOLIDATE (TAIL)": "#A78BFA",
                "EXIT / REPLACE": "#FB7185",
            }

            max_wt = max(float(scatter_df["portfolio_weight_pct"].max() or 20.0), 16.0)

            fig_matrix = go.Figure()

            # Shaded High-Risk Drag Zone: Weight > 8% & Quality Score < 50
            fig_matrix.add_shape(
                type="rect",
                x0=8.0,
                x1=max_wt + 4.0,
                y0=0.0,
                y1=50.0,
                fillcolor="rgba(251, 113, 133, 0.11)",
                line={"width": 1, "color": "rgba(251, 113, 133, 0.35)", "dash": "dot"},
                layer="below",
            )
            fig_matrix.add_annotation(
                x=(8.0 + max_wt + 4.0) / 2,
                y=25.0,
                text="HIGH-RISK DRAG ZONE",
                showarrow=False,
                font={"size": 10, "color": "#FB7185", "family": "-apple-system, BlinkMacSystemFont, 'SF Pro Display', sans-serif"},
                opacity=0.80,
            )

            # Plot bubble traces grouped by action verdict
            for verdict_name, v_df in scatter_df.groupby("action_verdict"):
                v_color = color_map.get(verdict_name, "#9CA3AF")
                bubble_sizes = np.clip(np.sqrt(v_df["current_value"]) / 12.0, 10.0, 36.0)

                custom_data = np.stack((
                    v_df["symbol_or_scheme"],
                    v_df["current_value"],
                    v_df["action_verdict"],
                    v_df["asset_class"],
                ), axis=-1)

                fig_matrix.add_trace(go.Scatter(
                    x=v_df["portfolio_weight_pct"],
                    y=v_df["quality_score"],
                    mode="markers+text",
                    name=verdict_name,
                    text=v_df["symbol_or_scheme"].apply(lambda s: s.replace(".NS", "")),
                    textposition="top center",
                    textfont={"size": 10, "color": "#D1D5DB"},
                    marker={
                        "size": bubble_sizes,
                        "color": v_color,
                        "opacity": 0.88,
                        "line": {"width": 1.5, "color": "#090B0F"},
                    },
                    customdata=custom_data,
                    hovertemplate=(
                        "<b>%{customdata[0]}</b> (%{customdata[3]})<br>"
                        "Weight: %{x:.2f}%<br>"
                        "Quality Score: %{y:.1f} / 100<br>"
                        "Value: ₹%{customdata[1]:,.0f}<br>"
                        "Verdict: %{customdata[2]}<extra></extra>"
                    ),
                ))

            fig_matrix.update_layout(
                height=340,
                xaxis={"title": "Portfolio Weight (%)", "ticksuffix": "%", "range": [0, max_wt + 5.0]},
                yaxis={"title": "FolioVerdict Quality Score (0–100)", "range": [10, 100]},
            )
            apply_modern_plotly_theme(fig_matrix)
            st.plotly_chart(fig_matrix, width="stretch", config=PLOTLY_CONFIG)

        # Diagnostic Alerts & Risk Telemetry
        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        st.markdown('<p class="section-kicker">Institutional Risk Diagnostics</p>', unsafe_allow_html=True)

        if telemetry["flags"]:
            for fl in telemetry["flags"]:
                sev = fl.get("severity", "MEDIUM")
                msg = fl.get("message", "")
                if sev == "HIGH":
                    st.error(msg, icon=":material/warning:")
                elif sev == "MEDIUM":
                    st.warning(msg, icon=":material/info:")
                else:
                    st.info(msg, icon=":material/lightbulb:")
        else:
            st.success("All portfolio diagnostic checks passed: no concentration, fee drag, or diworsification breaches detected.", icon=":material/check_circle:")

    # =========================================================================
    # Sub-View 3: Restructure Action Plan & Rebalance Sheet
    # =========================================================================
    elif audit_sub_view == "Restructure Action Plan & Rebalance Sheet":
        # Before vs After Impact Banner
        st.markdown('<p class="section-kicker">Rebalance Projections</p>', unsafe_allow_html=True)
        st.markdown('<h3 style="margin-top:-6px;font-size:1.15rem;font-weight:700;color:#F3F4F6">Projected Portfolio Impact (Before vs After)</h3>', unsafe_allow_html=True)

        score_lift = projections["score_after"] - projections["score_before"]
        b1_card = _sip_summary_card(
            "Health Score Lift",
            f"{projections['score_after']:.1f} / 100",
            f"Lift: ▲ +{score_lift:.1f} pts (Prior: {projections['score_before']:.1f})",
            "#D4A853",
            badge="Institutional Grade Projection",
            stagger_idx=1,
            icon_name="activity",
        )

        b2_card = _sip_summary_card(
            "Holding Count Streamlining",
            f"{projections['count_after']} Holdings",
            f"Streamlined from {projections['count_before']} positions",
            "#60A5FA",
            badge="Reduced Diworsification Drag",
            stagger_idx=2,
            icon_name="briefcase",
        )

        b3_card = _sip_summary_card(
            "Annual Fee Savings",
            f"{format_inr(projections['fee_savings'], compact=False)}/yr",
            "Compounded capital saved by switching to Direct",
            "#34D399" if projections["fee_savings"] > 0 else "#9CA3AF",
            badge="100% Retained Alpha",
            stagger_idx=3,
            icon_name="percent",
        )

        b4_card = _sip_summary_card(
            "Max Single Concentration",
            f"{projections['max_conc_after']:.1f}%",
            f"De-risked from {projections['max_conc_before']:.1f}% max weight",
            "#34D399" if projections["max_conc_after"] <= 12.0 else "#D4A853",
            badge="Aligned with Institutional Cap",
            stagger_idx=4,
            icon_name="sliders",
        )

        proj_c1, proj_c2, proj_c3, proj_c4 = st.columns(4)
        with proj_c1: st.markdown(b1_card, unsafe_allow_html=True)
        with proj_c2: st.markdown(b2_card, unsafe_allow_html=True)
        with proj_c3: st.markdown(b3_card, unsafe_allow_html=True)
        with proj_c4: st.markdown(b4_card, unsafe_allow_html=True)

        st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)

        # Grouped Action Cards
        st.markdown('<p class="section-kicker">Institutional Execution Roadmap</p>', unsafe_allow_html=True)
        st.markdown('<h3 style="margin-top:-6px;font-size:1.15rem;font-weight:700;color:#F3F4F6">Prioritized Restructuring Actions</h3>', unsafe_allow_html=True)

        plan_immediate = restructure_plan[restructure_plan["verdict"].isin(["SWITCH TO DIRECT", "EXIT / REPLACE"])]
        plan_rebalance = restructure_plan[restructure_plan["verdict"].isin(["TRIM", "CONSOLIDATE (TAIL)"])]
        plan_accumulate = restructure_plan[restructure_plan["verdict"] == "ACCUMULATE"]

        col_act1, col_act2, col_act3 = st.columns(3)

        with col_act1:
            st.markdown(
                f"""
                <div class="glass-card" style="padding:14px;border-top:2px solid #FB7185;min-height:220px">
                  <div style="display:flex;align-items:center;justify-content:space-between">
                    <span style="font-weight:700;color:#FB7185;font-size:0.9rem">1. Immediate Fixes</span>
                    <span class="status-pill" style="border-color:rgba(251,113,133,0.32);background:rgba(251,113,133,0.10);color:#FDA4AF">{len(plan_immediate)} Actions</span>
                  </div>
                  <div style="color:#9ca3af;font-size:0.75rem;margin:6px 0 10px">Exit laggards &amp; eliminate Regular Plan commissions</div>
                """,
                unsafe_allow_html=True,
            )
            if not plan_immediate.empty:
                for _, act in plan_immediate.iterrows():
                    st.markdown(
                        f"""
                        <div style="background:#151922;border:1px solid rgba(255,255,255,0.06);border-radius:8px;padding:8px 10px;margin-bottom:8px">
                          <div style="display:flex;justify-content:space-between;font-weight:600;font-size:0.8rem;color:#F3F4F6">
                            <span>{act['holding']}</span>
                            <span style="color:#FDA4AF">{act['verdict']}</span>
                          </div>
                          <div style="font-size:0.72rem;color:#9ca3af;margin-top:2px">{act['rationale']}</div>
                          <div style="font-size:0.7rem;color:#E6C378;margin-top:3px">Tax Note: {act['tax_impact']}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            else:
                st.caption("No laggards or regular plans detected.")
            st.markdown("</div>", unsafe_allow_html=True)

        with col_act2:
            st.markdown(
                f"""
                <div class="glass-card" style="padding:14px;border-top:2px solid #D4A853;min-height:220px">
                  <div style="display:flex;align-items:center;justify-content:space-between">
                    <span style="font-weight:700;color:#D4A853;font-size:0.9rem">2. Risk Rebalancing</span>
                    <span class="status-pill" style="border-color:rgba(212,168,83,0.32);background:rgba(212,168,83,0.10);color:#E6C378">{len(plan_rebalance)} Actions</span>
                  </div>
                  <div style="color:#9ca3af;font-size:0.75rem;margin:6px 0 10px">Trim concentration &amp; prune micro-tail clutter</div>
                """,
                unsafe_allow_html=True,
            )
            if not plan_rebalance.empty:
                for _, act in plan_rebalance.iterrows():
                    st.markdown(
                        f"""
                        <div style="background:#151922;border:1px solid rgba(255,255,255,0.06);border-radius:8px;padding:8px 10px;margin-bottom:8px">
                          <div style="display:flex;justify-content:space-between;font-weight:600;font-size:0.8rem;color:#F3F4F6">
                            <span>{act['holding']}</span>
                            <span style="color:#E6C378">{act['verdict']}</span>
                          </div>
                          <div style="font-size:0.72rem;color:#9ca3af;margin-top:2px">{act['rationale']}</div>
                          <div style="font-size:0.7rem;color:#6EE7B7;margin-top:3px">Trim Amount: {format_inr(act['action_amount'], compact=False)}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            else:
                st.caption("Zero concentration caps breached.")
            st.markdown("</div>", unsafe_allow_html=True)

        with col_act3:
            st.markdown(
                f"""
                <div class="glass-card" style="padding:14px;border-top:2px solid #34D399;min-height:220px">
                  <div style="display:flex;align-items:center;justify-content:space-between">
                    <span style="font-weight:700;color:#34D399;font-size:0.9rem">3. Reinvestment Targets</span>
                    <span class="status-pill" style="border-color:rgba(52,211,153,0.32);background:rgba(52,211,153,0.10);color:#6EE7B7">{len(plan_accumulate)} Actions</span>
                  </div>
                  <div style="color:#9ca3af;font-size:0.75rem;margin:6px 0 10px">Deploy trimmed capital into Core &amp; Metals Hedge</div>
                """,
                unsafe_allow_html=True,
            )
            if not plan_accumulate.empty:
                for _, act in plan_accumulate.iterrows():
                    st.markdown(
                        f"""
                        <div style="background:#151922;border:1px solid rgba(255,255,255,0.06);border-radius:8px;padding:8px 10px;margin-bottom:8px">
                          <div style="display:flex;justify-content:space-between;font-weight:600;font-size:0.8rem;color:#F3F4F6">
                            <span>{act['holding']}</span>
                            <span style="color:#6EE7B7">{act['verdict']}</span>
                          </div>
                          <div style="font-size:0.72rem;color:#9ca3af;margin-top:2px">{act['rationale']}</div>
                          <div style="font-size:0.7rem;color:#E6C378;margin-top:3px">Reinvestment: {format_inr(act['action_amount'], compact=False)}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            else:
                st.caption("Allocation aligned with policy.")
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)

        # Tax-Aware Rebalance Table & CSV Download
        tb_h1, tb_h2 = st.columns([3, 1.3])
        with tb_h1:
            st.markdown('<p class="section-kicker">Order Execution Sheet</p>', unsafe_allow_html=True)
            st.markdown('<h3 style="margin-top:-6px;font-size:1.15rem;font-weight:700;color:#F3F4F6">Complete Restructure Ledger &amp; Tax Impact</h3>', unsafe_allow_html=True)
        with tb_h2:
            csv_data = restructure_plan.to_csv(index=False)
            st.download_button(
                "Export Restructure Plan (CSV)",
                data=csv_data,
                file_name="FolioVerdict_Restructure_Plan.csv",
                mime="text/csv",
                icon=":material/download:",
                width="stretch",
            )

        restructure_display = restructure_plan.copy()
        restructure_display["Current Value (₹)"] = restructure_display["current_value"].apply(lambda v: format_inr(v, compact=False))
        restructure_display["Adjustment (₹)"] = restructure_display["delta_inr"].apply(lambda v: format_inr(v, compact=False))

        cols_reb = [
            "holding", "asset_class", "current_weight_pct", "Current Value (₹)",
            "verdict", "Adjustment (₹)", "replacement_target", "tax_impact"
        ]
        cols_reb_show = [c for c in cols_reb if c in restructure_display.columns]
        view_reb = restructure_display[cols_reb_show].rename(columns={
            "holding": "Holding",
            "asset_class": "Class",
            "current_weight_pct": "Current Weight (%)",
            "verdict": "Institutional Verdict",
            "replacement_target": "Suggested Target / Peer",
            "tax_impact": "FY 2026–27 Tax Guardrail",
        })

        st.dataframe(
            view_reb,
            width="stretch",
            hide_index=True,
            column_config={
                "Current Weight (%)": st.column_config.NumberColumn("Current Weight (%)", format="%.2f%%"),
            },
        )

    st.markdown('</div>', unsafe_allow_html=True)


def _safe_float_cell(row: pd.Series, column: str, default: float = float("nan")) -> float:
    if column not in row.index:
        return default
    try:
        val = float(row[column])
        return val if np.isfinite(val) else default
    except (TypeError, ValueError):
        return default


def _risk_tier_color(risk_tier: str) -> str:
    return {
        "Low Risk": "#34D399",
        "Moderate Risk": "#60A5FA",
        "High Risk": "#D4A853",
        "Extreme Risk": "#FB7185",
    }.get(risk_tier, "#9CA3AF")


def _cap_tier_style(cap_tier: str) -> tuple[str, str, str]:
    styles = {
        "Large Cap": ("rgba(212, 168, 83, 0.14)", "rgba(212, 168, 83, 0.40)", "#E6C378"),
        "Mid Cap": ("rgba(96, 165, 250, 0.14)", "rgba(96, 165, 250, 0.40)", "#60A5FA"),
        "Small Cap": ("rgba(52, 211, 153, 0.14)", "rgba(52, 211, 153, 0.40)", "#34D399"),
    }
    return styles.get(cap_tier, ("rgba(156, 163, 175, 0.14)", "rgba(156, 163, 175, 0.35)", "#CBD5E1"))


def _filter_opportunity_results(
    df: pd.DataFrame,
    *,
    cap_tier: str,
    sectors: list[str],
    pattern: str,
    min_match_score: float,
    min_roe: float,
    max_pe: float,
    max_de: float,
    max_downside_risk: float,
    max_drawdown: float,
    min_liquidity_cr: float,
) -> pd.DataFrame:
    """Apply responsive client-side filtering inside the Opportunity Finder fragment."""
    if df is None or df.empty:
        return pd.DataFrame(columns=df.columns if isinstance(df, pd.DataFrame) else [])

    filtered = df.copy()
    if cap_tier and cap_tier != "All Caps" and "Cap Tier" in filtered.columns:
        filtered = filtered.loc[
            filtered["Cap Tier"].astype(str).str.casefold() == cap_tier.casefold()
        ]
    if sectors and "Sector" in filtered.columns:
        accepted = {s.strip().casefold() for s in sectors if str(s).strip()}
        if accepted:
            filtered = filtered.loc[
                filtered["Sector"].astype(str).str.strip().str.casefold().isin(accepted)
            ]
    if pattern and pattern != "All patterns":
        req = pattern.strip().casefold()
        cat_match = (
            filtered["Pattern Category"].astype(str).str.casefold() == req
            if "Pattern Category" in filtered.columns
            else pd.Series(False, index=filtered.index)
        )
        name_match = (
            filtered["Detected Pattern"].astype(str).str.casefold().str.contains(req, regex=False)
            if "Detected Pattern" in filtered.columns
            else pd.Series(False, index=filtered.index)
        )
        filtered = filtered.loc[cat_match | name_match]
    if "Match Score" in filtered.columns:
        scores = pd.to_numeric(filtered["Match Score"], errors="coerce").fillna(0.0)
        filtered = filtered.loc[scores >= float(min_match_score)]
    if min_roe > 0 and "ROE (%)" in filtered.columns:
        roe_vals = pd.to_numeric(filtered["ROE (%)"], errors="coerce")
        filtered = filtered.loc[roe_vals.notna() & (roe_vals >= float(min_roe))]
    if "P/E" in filtered.columns:
        pe_vals = pd.to_numeric(filtered["P/E"], errors="coerce")
        filtered = filtered.loc[pe_vals.isna() | (pe_vals <= float(max_pe))]
    if "Debt/Equity" in filtered.columns:
        de_vals = pd.to_numeric(filtered["Debt/Equity"], errors="coerce")
        sector_series = (
            filtered["Sector"].astype(str).str.casefold()
            if "Sector" in filtered.columns
            else pd.Series("", index=filtered.index)
        )
        is_financial = (
            sector_series.str.contains("financial", regex=False)
            | sector_series.str.contains("bank", regex=False)
            | sector_series.str.contains("insurance", regex=False)
        )
        filtered = filtered.loc[is_financial | de_vals.isna() | (de_vals <= float(max_de))]
    if "Downside Risk Score" in filtered.columns:
        risk_vals = pd.to_numeric(filtered["Downside Risk Score"], errors="coerce").fillna(0.0)
        filtered = filtered.loc[risk_vals <= float(max_downside_risk)]
    if "1Y Max DD (%)" in filtered.columns:
        dd_vals = pd.to_numeric(filtered["1Y Max DD (%)"], errors="coerce").fillna(0.0)
        filtered = filtered.loc[dd_vals <= float(max_drawdown)]
    if "Daily Liq (₹ Cr)" in filtered.columns:
        liq_vals = pd.to_numeric(filtered["Daily Liq (₹ Cr)"], errors="coerce").fillna(float("inf"))
        filtered = filtered.loc[liq_vals >= float(min_liquidity_cr)]
    return filtered.reset_index(drop=True)


def _render_opportunity_podium_card(row: pd.Series, rank: int, badge_label: str) -> str:
    cap_tier = str(row.get("Cap Tier") or "Large Cap")
    cap_bg, cap_border, cap_fg = _cap_tier_style(cap_tier)
    mkt_cap_cr = _safe_float_cell(row, "Mkt Cap (₹ Cr)")
    mkt_cap_str = (
        f"{format_inr(mkt_cap_cr, precision=0, show_symbol=True, compact=False)} Cr"
        if np.isfinite(mkt_cap_cr) and mkt_cap_cr > 0
        else "Cap N/A"
    )
    ticker = html.escape(str(row["Ticker"]))
    sector = html.escape(str(row.get("Sector") or "Equity"))
    match_score = float(_safe_float_cell(row, "Match Score", 50.0))
    pattern_name = html.escape(str(row.get("Detected Pattern") or "Structural"))

    roe = _safe_float_cell(row, "ROE (%)")
    pe = _safe_float_cell(row, "P/E")
    roe_pe_str = (
        f"{roe:.1f}% / {pe:.1f}x"
        if np.isfinite(roe) and np.isfinite(pe)
        else f"{roe:.1f}% / N/A"
        if np.isfinite(roe)
        else f"N/A / {pe:.1f}x"
        if np.isfinite(pe)
        else "N/A"
    )

    risk_score = _safe_float_cell(row, "Downside Risk Score", 50.0)
    risk_tier = str(row.get("Downside Risk Tier") or "Moderate Risk")
    risk_color = _risk_tier_color(risk_tier)
    cvar_95 = _safe_float_cell(row, "95% Mo. CVaR (%)", 0.0)
    sl_risk = _safe_float_cell(row, "SL Risk (%)", 0.0)
    max_pos = _safe_float_cell(row, "Max Alloc (%)", 0.0)
    rr_ratio = _safe_float_cell(row, "R:R", 0.0)

    entry = format_inr(float(row["Entry (₹)"]), compact=False)
    target = format_inr(float(row["Target (₹)"]), compact=False)
    rank_icon = "trophy" if rank == 1 else "medal"

    return f"""
    <div class="glass-card podium-card rank-{rank} fv-card-stagger-{rank}" style="min-height:240px">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px">
        <span style="display:inline-flex;align-items:center;padding:2px 8px;border-radius:999px;background:{cap_bg};border:1px solid {cap_border};color:{cap_fg};font-size:0.66rem;font-weight:800;letter-spacing:0.06em;text-transform:uppercase">{html.escape(badge_label)}</span>
        <span class="fv-icon-badge">{render_icon(rank_icon, size=14, color="#D4A853")}</span>
      </div>
      <div style="display:flex;justify-content:space-between;align-items:baseline;margin-top:10px;gap:8px">
        <span style="font-size:1.05rem;font-weight:800;color:#F3F4F6">{ticker}</span>
        <span class="tabular-nums" style="font-size:0.74rem;color:#9CA3AF;font-weight:600">{html.escape(mkt_cap_str)}</span>
      </div>
      <div style="color:#9CA3AF;font-size:0.74rem;margin-top:2px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis">{sector}</div>
      <div class="score-line" style="margin:10px 0 4px">
        <span class="score-value tabular-nums" style="font-size:1.6rem;color:#D4A853">{match_score:.1f}</span>
        <span class="score-max">/ 100</span>
        <span style="margin-left:auto;display:inline-flex;align-items:center;gap:4px;font-size:0.72rem;color:#D1D5DB;font-weight:600">{render_icon("crosshair", size=12, color="#60A5FA")} {pattern_name}</span>
      </div>
      <div class="score-bar-track"><div class="score-bar-fill" style="width:{min(100.0, max(0.0, match_score)):.1f}%"></div></div>
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;border-top:1px solid rgba(255,255,255,0.08);padding-top:10px;margin-top:6px">
        <div>
          <span class="mini-label">ROE / P-E</span>
          <span class="mini-value tabular-nums" style="color:#E5E7EB">{html.escape(roe_pe_str)}</span>
        </div>
        <div>
          <span class="mini-label">Downside Risk</span>
          <span class="mini-value tabular-nums" style="color:{risk_color}">{html.escape(risk_tier)} · {risk_score:.1f}</span>
        </div>
        <div>
          <span class="mini-label">Est. Worst Mo. (95% CVaR)</span>
          <span class="mini-value tabular-nums" style="color:#FDA4AF">-{cvar_95:.1f}%</span>
        </div>
        <div>
          <span class="mini-label">SL Risk / Max Pos</span>
          <span class="mini-value tabular-nums" style="color:#CBD5E1">{sl_risk:.1f}% / {max_pos:.1f}%</span>
        </div>
      </div>
      <div class="tabular-nums" style="color:#9CA3AF;font-size:0.75rem;margin-top:10px;padding-top:8px;border-top:1px solid rgba(255,255,255,0.06)">
        Entry {html.escape(entry)} · Target {html.escape(target)} (R:R {rr_ratio:.2f}x)
      </div>
    </div>
    """


@st.fragment
def _render_stock_opportunity_finder() -> None:
    """Render cached, all-cap investment-term opportunity discovery with downside risk modeling."""
    from stock_finder import find_stock_opportunities, load_batch_ohlcv

    st.markdown('<div class="fv-view-enter">', unsafe_allow_html=True)
    try:
        st.markdown(
            """
            <div class="workspace-header">
              <div>
                <h2 class="workspace-title">NSE All-Cap Opportunity &amp; Downside Risk Finder</h2>
                <p class="workspace-subtitle">Large, Mid &amp; Small Cap discovery ranked by term horizon, chart structure, fundamentals, and downside tail risk.</p>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Row 1: Investment Term + Market Cap Filter Pills
        r1_c1, r1_c2 = st.columns([1.2, 1.0], gap="medium")
        with r1_c1:
            term = st.segmented_control(
                "Investment term",
                options=["Intraday", "Short-Term (Swing)", "Medium-Term", "Long-Term"],
                key="opportunity_investment_term",
                selection_mode="single",
                width="content",
            )
            if not term:
                term = "Medium-Term"
        with r1_c2:
            selected_cap = st.segmented_control(
                "Market cap scope",
                options=["All Caps", "Large Cap", "Mid Cap", "Small Cap"],
                key="opportunity_cap_filter",
                selection_mode="single",
                width="content",
            )
            if not selected_cap:
                selected_cap = "All Caps"

        raw_existing = st.session_state.get("opportunity_results")
        base_sectors = [
            "Technology",
            "Financial Services",
            "Consumer Defensive",
            "Consumer Cyclical",
            "Industrials",
            "Healthcare",
            "Energy",
            "Basic Materials",
            "Utilities",
            "Communication Services",
            "Real Estate",
        ]
        if isinstance(raw_existing, pd.DataFrame) and not raw_existing.empty and "Sector" in raw_existing.columns:
            dynamic_sectors = [
                str(s).strip()
                for s in raw_existing["Sector"].dropna().unique()
                if str(s).strip() and str(s).strip() != "Unknown"
            ]
            sectors = sorted(set(base_sectors) | set(dynamic_sectors))
        else:
            sectors = base_sectors

        pattern_options = [
            "All patterns",
            "Reversal",
            "Continuation",
            "Trend",
            "Pullback",
            "Structural fallback",
        ]

        # Row 2: Scan Scope + Pattern Type + Sector Multiselect
        r2_c1, r2_c2, r2_c3 = st.columns([1.3, 1.0, 1.5], gap="medium")
        with r2_c1:
            scan_scope = st.selectbox(
                "Universe mode",
                options=[
                    "Curated All-Cap (Fast · 90 Stocks)",
                    "Extended Nifty 500 (Deep Scan)",
                ],
                key="opportunity_scan_scope",
            )
        with r2_c2:
            selected_pattern = st.selectbox(
                "Pattern",
                options=pattern_options,
                key="opportunity_pattern_filter",
            )
        with r2_c3:
            selected_sectors = st.multiselect(
                "Sector",
                options=sectors,
                key="opportunity_sector_filter",
            )

        with st.expander("Fundamental & Downside Risk Guardrails", expanded=False, icon=":material/tune:"):
            g_col1, g_col2 = st.columns(2, gap="medium")
            with g_col1:
                st.caption("Fundamental & match thresholds")
                minimum_score = st.slider(
                    "Minimum match score",
                    min_value=0,
                    max_value=100,
                    value=50,
                    step=5,
                    key="opportunity_min_match_score",
                )
                min_roe = st.slider(
                    "Min ROE (%)",
                    min_value=0,
                    max_value=40,
                    value=0,
                    step=2,
                    key="opportunity_min_roe",
                )
                max_pe = st.slider(
                    "Max P/E",
                    min_value=10,
                    max_value=150,
                    value=120,
                    step=5,
                    key="opportunity_max_pe",
                )
                max_de = st.slider(
                    "Max Debt/Equity (%) · Financials auto-exempt",
                    min_value=0,
                    max_value=400,
                    value=250,
                    step=10,
                    key="opportunity_max_de",
                )
            with g_col2:
                st.caption("Downside tail-risk & liquidity guardrails")
                max_downside_risk = st.slider(
                    "Max Downside Risk Score",
                    min_value=10,
                    max_value=100,
                    value=75,
                    step=5,
                    key="opportunity_max_downside_risk",
                )
                max_drawdown = st.slider(
                    "Max 1Y Drawdown (%)",
                    min_value=10,
                    max_value=80,
                    value=35,
                    step=5,
                    key="opportunity_max_drawdown",
                )
                min_liquidity = st.slider(
                    "Min Daily Liquidity (₹ Cr)",
                    min_value=0,
                    max_value=100,
                    value=5,
                    step=1,
                    key="opportunity_min_liquidity",
                )

        risk_profile = str(st.session_state.get("risk_profile", "Balanced"))
        scan_filters: dict[str, Any] = {
            "cap_tier": selected_cap,
            "sector": list(selected_sectors),
            "min_match_score": float(minimum_score),
            "min_roe": float(min_roe),
            "max_pe": float(max_pe),
            "max_de": float(max_de),
            "max_downside_risk": float(max_downside_risk),
            "max_drawdown": float(max_drawdown),
            "min_liquidity_cr": float(min_liquidity),
            "scan_scope": scan_scope,
            "risk_profile": risk_profile,
        }
        if selected_pattern != "All patterns":
            scan_filters["pattern"] = selected_pattern

        if st.button(
            "Scan opportunities",
            key="opportunity_scan_button",
            icon=":material/radar:",
            width="stretch",
        ):
            slot = st.container()
            with slot.skeleton():
                try:
                    scanned_df = find_stock_opportunities(term, scan_filters)
                    st.session_state["opportunity_scan_error"] = None
                except Exception as exc:
                    scanned_df = pd.DataFrame()
                    st.session_state["opportunity_scan_error"] = str(exc)
                st.session_state["opportunity_results"] = scanned_df
                st.session_state["opportunity_scan_filters"] = scan_filters
            if not scanned_df.empty:
                st.toast("All-cap opportunity scan complete", icon=":material/check_circle:")
            elif not st.session_state["opportunity_scan_error"]:
                st.warning("No opportunities matched the selected filters.", icon=":material/warning:")

        raw_results = st.session_state.get("opportunity_results")
        if not isinstance(raw_results, pd.DataFrame):
            raw_results = pd.DataFrame()
            st.session_state["opportunity_results"] = raw_results

        scan_error = st.session_state.get("opportunity_scan_error")
        if scan_error:
            st.error(f"Opportunity scan failed: {scan_error}")
            return

        if raw_results.empty:
            st.info("Choose term, market-cap scope, and guardrails, then click Scan opportunities.")
            return

        results = _filter_opportunity_results(
            raw_results,
            cap_tier=selected_cap,
            sectors=list(selected_sectors),
            pattern=selected_pattern,
            min_match_score=float(minimum_score),
            min_roe=float(min_roe),
            max_pe=float(max_pe),
            max_de=float(max_de),
            max_downside_risk=float(max_downside_risk),
            max_drawdown=float(max_drawdown),
            min_liquidity_cr=float(min_liquidity),
        )

        last_scan_filters = st.session_state.get("opportunity_scan_filters") or {}
        if last_scan_filters:
            widened = (
                float(max_downside_risk) > float(last_scan_filters.get("max_downside_risk", 100.0))
                or float(max_drawdown) > float(last_scan_filters.get("max_drawdown", 100.0))
                or float(min_liquidity) < float(last_scan_filters.get("min_liquidity_cr", 0.0))
                or float(minimum_score) < float(last_scan_filters.get("min_match_score", 0.0))
                or (selected_cap == "All Caps" and last_scan_filters.get("cap_tier") not in (None, "All Caps"))
            )
            if widened:
                st.caption("Guardrails widened beyond last scan — click Scan opportunities to include previously excluded stocks.")

        if results.empty:
            st.warning("No scanned stocks remain under current cap or downside risk filters.", icon=":material/warning:")
            return

        # 2. All-Cap Top Suggestions Showcase (3 staggered podium cards)
        if selected_cap == "All Caps" and "Cap Tier" in results.columns:
            st.markdown('<p class="section-kicker" style="margin-top:20px">All-Cap Top Suggestions (#1 Per Market-Cap Tier)</p>', unsafe_allow_html=True)
            tier_cards = st.columns(3)
            for idx, tier_name in enumerate(("Large Cap", "Mid Cap", "Small Cap"), start=1):
                tier_rows = results.loc[results["Cap Tier"] == tier_name]
                with tier_cards[idx - 1]:
                    if not tier_rows.empty:
                        st.markdown(
                            _render_opportunity_podium_card(
                                tier_rows.iloc[0],
                                rank=idx,
                                badge_label=tier_name.upper(),
                            ),
                            unsafe_allow_html=True,
                        )
                    else:
                        cap_bg, cap_border, cap_fg = _cap_tier_style(tier_name)
                        st.markdown(
                            f"""
                            <div class="empty-state-card fv-card-stagger-{idx}" style="min-height:240px;margin:0;display:flex;flex-direction:column;justify-content:center;align-items:center">
                              <span style="padding:2px 10px;border-radius:999px;background:{cap_bg};border:1px solid {cap_border};color:{cap_fg};font-size:0.68rem;font-weight:800;letter-spacing:0.06em;text-transform:uppercase;margin-bottom:10px">{html.escape(tier_name.upper())}</span>
                              <div class="empty-state-title" style="font-size:0.95rem">No {html.escape(tier_name)} matches</div>
                              <div class="empty-state-desc" style="margin-bottom:0">Loosen risk or match-score guardrails to surface picks in this tier.</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
        else:
            st.markdown(
                f'<p class="section-kicker" style="margin-top:20px">Top {html.escape(selected_cap)} Opportunities</p>',
                unsafe_allow_html=True,
            )
            top_cards = st.columns(3)
            for rank, (_, row) in enumerate(results.head(3).iterrows(), start=1):
                tier_badge = str(row.get("Cap Tier") or selected_cap).upper()
                with top_cards[rank - 1]:
                    st.markdown(
                        _render_opportunity_podium_card(row, rank=rank, badge_label=f"#{rank} · {tier_badge}"),
                        unsafe_allow_html=True,
                    )

        # 3. Screened Opportunities Leaderboard
        st.markdown('<p class="section-kicker" style="margin-top:24px">All-Cap Screened Opportunities Leaderboard</p>', unsafe_allow_html=True)
        leaderboard_df = pd.DataFrame({
            "Ticker": results["Ticker"],
            "Cap Tier": results["Cap Tier"] if "Cap Tier" in results.columns else "Large Cap",
            "Mkt Cap (₹ Cr)": results["Mkt Cap (₹ Cr)"] if "Mkt Cap (₹ Cr)" in results.columns else np.nan,
            "Sector": results["Sector"],
            "CMP (₹)": results["CMP (₹)"],
            "Match Score": results["Match Score"],
            "Fundamentals": results["Fundamental Score"],
            "Detected Pattern": results["Detected Pattern"],
            "Downside Risk": results["Downside Risk"] if "Downside Risk" in results.columns else "● Moderate (50.0)",
            "1Y Max DD (%)": results["1Y Max DD (%)"] if "1Y Max DD (%)" in results.columns else np.nan,
            "95% Mo. CVaR (%)": results["95% Mo. CVaR (%)"] if "95% Mo. CVaR (%)" in results.columns else np.nan,
            "Downside Beta": results["Downside Beta"] if "Downside Beta" in results.columns else np.nan,
            "SL Risk (%)": results["SL Risk (%)"] if "SL Risk (%)" in results.columns else np.nan,
            "R:R": results["R:R"],
            "Daily Liq (₹ Cr)": results["Daily Liq (₹ Cr)"] if "Daily Liq (₹ Cr)" in results.columns else np.nan,
            "Max Alloc (%)": results["Max Alloc (%)"] if "Max Alloc (%)" in results.columns else np.nan,
        })
        st.dataframe(
            leaderboard_df,
            width="stretch",
            hide_index=True,
            alt="All-cap NSE opportunity leaderboard with downside risk telemetry",
            column_config={
                "Mkt Cap (₹ Cr)": st.column_config.NumberColumn("Mkt Cap (₹ Cr)", format="₹%,.0f"),
                "CMP (₹)": st.column_config.NumberColumn("CMP (₹)", format="₹%.2f"),
                "Match Score": st.column_config.ProgressColumn("Match Score", min_value=0, max_value=100, format="%.1f"),
                "Fundamentals": st.column_config.ProgressColumn("Fundamentals", min_value=0, max_value=100, format="%.1f"),
                "1Y Max DD (%)": st.column_config.NumberColumn("1Y Max DD (%)", format="%.2f%%"),
                "95% Mo. CVaR (%)": st.column_config.NumberColumn("95% Mo. CVaR (%)", format="%.2f%%"),
                "Downside Beta": st.column_config.NumberColumn("Downside Beta", format="%.2fx"),
                "SL Risk (%)": st.column_config.NumberColumn("SL Risk (%)", format="%.2f%%"),
                "R:R": st.column_config.NumberColumn("R:R", format="%.2fx"),
                "Daily Liq (₹ Cr)": st.column_config.NumberColumn("Daily Liq (₹ Cr)", format="₹%.2f"),
                "Max Alloc (%)": st.column_config.NumberColumn("Max Alloc (%)", format="%.2f%%"),
            },
        )

        # 4. Interactive Visual Inspector (2-Pill Inline Toggle)
        st.markdown('<p class="section-kicker" style="margin-top:24px">Visual Risk &amp; Technical Inspector</p>', unsafe_allow_html=True)
        chart_mode = st.segmented_control(
            "Inspector chart",
            options=[
                ":material/candlestick_chart: Pattern & Risk Candlestick",
                ":material/scatter_plot: All-Cap Risk Frontier",
            ],
            key="opportunity_chart_mode",
            selection_mode="single",
            label_visibility="collapsed",
        )
        if not chart_mode:
            chart_mode = ":material/candlestick_chart: Pattern & Risk Candlestick"

        if chart_mode == ":material/scatter_plot: All-Cap Risk Frontier":
            frontier_fig = go.Figure()
            frontier_fig.add_shape(
                type="rect",
                x0=0.0,
                x1=45.0,
                y0=65.0,
                y1=100.0,
                fillcolor="rgba(212, 168, 83, 0.09)",
                line={"width": 1, "color": "rgba(212, 168, 83, 0.38)", "dash": "dot"},
                layer="below",
            )
            frontier_fig.add_annotation(
                x=22.5,
                y=97.0,
                text="High-Conviction, Controlled-Downside Sweet Spot",
                showarrow=False,
                font={"size": 10.5, "color": "#E6C378", "family": "-apple-system, BlinkMacSystemFont, 'SF Pro Display', sans-serif"},
            )
            tier_colors = {
                "Large Cap": "#D4A853",
                "Mid Cap": "#60A5FA",
                "Small Cap": "#34D399",
            }
            frontier_df = results.copy()
            if "Cap Tier" not in frontier_df.columns:
                frontier_df["Cap Tier"] = "Large Cap"
            if "Downside Risk Score" not in frontier_df.columns:
                frontier_df["Downside Risk Score"] = 50.0

            for tier_name in ("Large Cap", "Mid Cap", "Small Cap"):
                t_df = frontier_df.loc[frontier_df["Cap Tier"] == tier_name]
                if t_df.empty:
                    continue
                rr_series = pd.to_numeric(t_df["R:R"], errors="coerce").fillna(1.0)
                bubble_sizes = np.clip(10.0 + rr_series * 8.0, 12.0, 38.0)
                hover_texts = []
                for _, frow in t_df.iterrows():
                    mkt_cap_v = _safe_float_cell(frow, "Mkt Cap (₹ Cr)")
                    cap_txt = f"₹{mkt_cap_v:,.0f} Cr" if np.isfinite(mkt_cap_v) else "N/A"
                    hover_texts.append(
                        f"<b>{frow['Ticker']}</b> ({tier_name} · {cap_txt})<br>"
                        f"Match Score: {float(frow['Match Score']):.1f} / 100<br>"
                        f"Downside Risk: {_safe_float_cell(frow, 'Downside Risk Score', 50.0):.1f} / 100 ({frow.get('Downside Risk Tier', 'Moderate')})<br>"
                        f"1Y Max DD: {_safe_float_cell(frow, '1Y Max DD (%)', 0.0):.1f}% · 95% CVaR: -{_safe_float_cell(frow, '95% Mo. CVaR (%)', 0.0):.1f}%<br>"
                        f"Downside Beta: {_safe_float_cell(frow, 'Downside Beta', 1.0):.2f}x · R:R: {_safe_float_cell(frow, 'R:R', 0.0):.2f}x<br>"
                        f"Suggested Max Alloc: {_safe_float_cell(frow, 'Max Alloc (%)', 0.0):.1f}%"
                    )

                frontier_fig.add_trace(
                    go.Scatter(
                        x=pd.to_numeric(t_df["Downside Risk Score"], errors="coerce").fillna(50.0),
                        y=pd.to_numeric(t_df["Match Score"], errors="coerce").fillna(50.0),
                        mode="markers+text",
                        name=tier_name,
                        text=t_df["Ticker"].astype(str).str.replace(".NS", "", regex=False),
                        textposition="top center",
                        textfont={"size": 10, "color": "#E5E7EB"},
                        marker={
                            "size": bubble_sizes,
                            "color": tier_colors.get(tier_name, "#9CA3AF"),
                            "opacity": 0.88,
                            "line": {"width": 1.5, "color": "#090B0F"},
                        },
                        customdata=hover_texts,
                        hovertemplate="%{customdata}<extra></extra>",
                    )
                )

            frontier_fig.add_vline(x=45, line_dash="dash", line_color="rgba(156,163,175,0.35)")
            frontier_fig.add_hline(y=65, line_dash="dash", line_color="rgba(156,163,175,0.35)")
            frontier_fig.update_layout(
                title="All-Cap Opportunity vs. Downside Risk Frontier (Bubble Size = R:R)",
                xaxis={"title": "Downside Risk Score (0–100, Lower is Safer)", "range": [0, 100]},
                yaxis={"title": "Opportunity Match Score (0–100, Higher is Stronger)", "range": [0, 100]},
                height=500,
            )
            apply_modern_plotly_theme(frontier_fig)
            frontier_fig.update_layout(hovermode="closest")
            st.plotly_chart(
                frontier_fig,
                width="stretch",
                config=PLOTLY_CONFIG,
                alt="Scatter frontier plotting downside risk score against opportunity match score across cap tiers",
            )
            return

        ticker_options = results["Ticker"].tolist()
        if st.session_state.get("opportunity_selected_ticker") not in ticker_options:
            st.session_state["opportunity_selected_ticker"] = ticker_options[0]
        selected_ticker = st.selectbox(
            "Select opportunity",
            options=ticker_options,
            key="opportunity_selected_ticker",
        )
        if selected_ticker not in ticker_options:
            selected_ticker = ticker_options[0]
        selected = results.loc[results["Ticker"] == selected_ticker].iloc[0]

        data = load_batch_ohlcv([selected_ticker])
        frame = data.get(selected_ticker, pd.DataFrame())
        if not has_valid_candlestick_columns(frame):
            st.warning("Candlestick data is unavailable for the selected stock.")
            return

        fig = go.Figure()
        fig.add_trace(go.Candlestick(
            x=frame.index,
            open=frame["Open"],
            high=frame["High"],
            low=frame["Low"],
            close=frame["Close"],
            name=selected_ticker,
            increasing_line_color="#34D399",
            decreasing_line_color="#FB7185",
        ))

        geometry = selected.get("overlay_geometry") or {}
        if isinstance(geometry, dict):
            pivot_points = geometry.get("pivot_points") or []
            if pivot_points:
                pivot_x = [frame.index[min(int(point["index"]), len(frame) - 1)] for point in pivot_points]
                pivot_y = [float(point["price"]) for point in pivot_points]
                fig.add_trace(go.Scatter(
                    x=pivot_x,
                    y=pivot_y,
                    mode="markers",
                    name="Pivot",
                    marker={"size": 7, "symbol": "circle-open", "color": "#D4A853"},
                ))

            resistance = geometry.get("resistance_line", {}).get("price")
            support = geometry.get("support_line", {}).get("price")
            if resistance is not None:
                resistance = float(resistance)
                fig.add_hline(y=resistance, line_dash="dot", line_color="#60A5FA", annotation_text=f"Resistance {format_inr(resistance, compact=False)}")
            if support is not None:
                support = float(support)
                fig.add_hline(y=support, line_dash="dot", line_color="#A78BFA", annotation_text=f"Support {format_inr(support, compact=False)}")

        entry = float(selected["Entry (₹)"])
        stop = float(selected["Stop Loss (₹)"])
        target = float(selected["Target (₹)"])
        stop_pct = ((stop - entry) / entry * 100.0) if entry > 0 else 0.0
        target_pct = ((target - entry) / entry * 100.0) if entry > 0 else 0.0

        fig.add_hline(y=entry, line_dash="dash", line_color="#F3F4F6", annotation_text=f"Entry {format_inr(entry, compact=False)}")
        fig.add_hline(y=stop, line_dash="dash", line_color="#FB7185", annotation_text=f"Stop {format_inr(stop, compact=False)} ({stop_pct:+.1f}%)")
        fig.add_hline(y=target, line_dash="dash", line_color="#34D399", annotation_text=f"Target {format_inr(target, compact=False)} ({target_pct:+.1f}%)")

        cap_label = str(selected.get("Cap Tier") or "NSE Equity")
        fig.update_layout(
            title=f"{selected_ticker} · {cap_label} · {selected['Detected Pattern']}",
            height=500,
            xaxis_rangeslider_visible=False,
            yaxis_title="Price (₹)",
        )
        st.plotly_chart(
            apply_modern_plotly_theme(fig),
            width="stretch",
            config=PLOTLY_CONFIG,
            alt=f"Candlestick pattern and trade geometry chart for {selected_ticker}",
        )

        # Downside Risk X-Ray Card underneath Candlestick
        d_risk_score = _safe_float_cell(selected, "Downside Risk Score", 50.0)
        d_risk_tier = str(selected.get("Downside Risk Tier") or "Moderate Risk")
        d_risk_color = _risk_tier_color(d_risk_tier)
        max_dd = _safe_float_cell(selected, "1Y Max DD (%)", 0.0)
        d_beta = _safe_float_cell(selected, "Downside Beta", 1.0)
        var_95 = _safe_float_cell(selected, "95% Mo. VaR (%)", 0.0)
        cvar_95 = _safe_float_cell(selected, "95% Mo. CVaR (%)", 0.0)
        sortino = _safe_float_cell(selected, "Sortino", 0.0)
        turnover_cr = _safe_float_cell(selected, "Daily Liq (₹ Cr)", 0.0)
        max_pos_pct = _safe_float_cell(selected, "Max Alloc (%)", 0.0)
        liq_caution = bool(selected.get("Liquidity Caution", turnover_cr < 10.0))
        liq_badge = (
            '<span style="margin-left:6px;padding:1px 6px;border-radius:999px;background:rgba(212,168,83,0.16);border:1px solid rgba(212,168,83,0.45);color:#E6C378;font-size:0.64rem;font-weight:700">LIQUIDITY CAUTION</span>'
            if liq_caution and turnover_cr > 0
            else ""
        )

        st.markdown(
            f"""
            <div class="glass-card" style="min-height:auto;margin-top:8px;margin-bottom:14px">
              <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px;margin-bottom:12px">
                <div style="display:inline-flex;align-items:center;gap:8px">
                  <span class="fv-icon-badge rose">{render_icon("shield_alert", size=15, color=d_risk_color)}</span>
                  <span style="font-size:0.86rem;font-weight:700;color:#F3F4F6">Downside Risk X-Ray · {html.escape(selected_ticker)}</span>
                </div>
                <span class="tabular-nums" style="font-size:0.78rem;font-weight:700;color:{d_risk_color}">{html.escape(d_risk_tier)} · Score {d_risk_score:.1f} / 100</span>
              </div>
              <div style="display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:12px">
                <div>
                  <span class="mini-label">1Y Max Drawdown</span>
                  <span class="mini-value tabular-nums" style="color:#FDA4AF">-{max_dd:.2f}%</span>
                </div>
                <div>
                  <span class="mini-label">Downside Beta (Nifty)</span>
                  <span class="mini-value tabular-nums" style="color:#E5E7EB">{d_beta:.2f}x</span>
                </div>
                <div>
                  <span class="mini-label">95% Mo. VaR / CVaR</span>
                  <span class="mini-value tabular-nums" style="color:#E6C378">-{var_95:.1f}% / -{cvar_95:.1f}%</span>
                </div>
                <div>
                  <span class="mini-label">Sortino Ratio</span>
                  <span class="mini-value tabular-nums" style="color:#34D399">{sortino:.2f}</span>
                </div>
                <div>
                  <span class="mini-label">Daily Turnover</span>
                  <span class="mini-value tabular-nums" style="color:#E5E7EB">₹{turnover_cr:,.2f} Cr{liq_badge}</span>
                </div>
                <div>
                  <span class="mini-label">Suggested Max Pos ({html.escape(cap_label)})</span>
                  <span class="mini-value tabular-nums" style="color:#60A5FA">{max_pos_pct:.2f}%</span>
                </div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        detail_col1, detail_col2 = st.columns(2)
        with detail_col1:
            st.caption("Fundamental strengths")
            for strength in selected.get("fundamental_strengths", []):
                st.markdown(f"- {html.escape(str(strength))}")
        with detail_col2:
            st.caption("Technical rules")
            for rule in selected.get("technical_rules", []):
                st.markdown(f"- {html.escape(str(rule))}")
    finally:
        st.markdown('</div>', unsafe_allow_html=True)


@st.fragment
def _render_stocks_workspace() -> None:
    stocks_sub_view = st.segmented_control(
        "Stocks view",
        options=["Deep-Dive & Watchlist", "Opportunity Finder"],
        default="Deep-Dive & Watchlist",
        key="stocks_sub_view_toggle",
        selection_mode="single",
        width="content",
    )
    if stocks_sub_view == "Opportunity Finder":
        _render_stock_opportunity_finder()
    else:
        _render_stock_screener()


def _dashboard_fragment() -> None:
    with st.sidebar:
        st.markdown('<p class="section-kicker">Portfolio lens</p>', unsafe_allow_html=True)
        st.segmented_control(
            "Risk profile",
            options=[*PRESETS, "Custom"],
            format_func=lambda x: RISK_PROFILE_LABELS.get(x, x),
            key="risk_profile",
            on_change=_apply_profile_preset,
            width="stretch",
            wrap=False,
            help="Safe (Conservative), Balanced, Growth (Aggressive), or Custom weights",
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

        active_weights = _current_weights()
        if sum(active_weights.values()) == 0:
            st.warning("All factor weights are set to 0%. Ratings require at least one positive factor weight.", icon=":material/warning:")
            if st.button("Restore Balanced Weights", key="guardrail_restore_zero_weights", icon=":material/restart_alt:"):
                _reset_weights()
                st.toast("Restored Balanced risk profile weights.", icon=":material/restart_alt:")
                st.rerun()

        normalized_weights = normalize_weights(active_weights)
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
        with st.popover("Methodology", icon=":material/info:", width="stretch"):
            _render_methodology_popover_content()
        if st.button(
            "Reset Weights",
            key="sidebar_reset_weights",
            icon=":material/restart_alt:",
            width="stretch",
            help="Restore the Balanced profile weights.",
        ):
            _reset_weights()
            st.toast("Restored Balanced profile weights.", icon=":material/restart_alt:")
            st.rerun()

    # 1. Unified Sticky Top Header Bar (Brand on left, All 7 Workspaces in center, Compact utilities on right)
    with st.container(key="fv_top_header"):
        col_brand, col_nav, col_actions = st.columns([1.6, 7.5, 0.9], vertical_alignment="center", gap="small", wrap=False)

        with col_brand:
            brand_svg = render_icon("brand_logo", size=15, color="#D4A853")
            st.markdown(
                (
                    '<div style="display:inline-flex;align-items:center;gap:8px;height:34px;line-height:1;margin:0;padding:0;white-space:nowrap;">'
                    '<span style="display:inline-flex;align-items:center;justify-content:center;width:26px;height:26px;border-radius:7px;'
                    'background:linear-gradient(135deg,rgba(212,168,83,0.18),rgba(17,20,27,0.95));'
                    'border:1px solid rgba(212,168,83,0.40);flex-shrink:0;">'
                    f'{brand_svg}'
                    '</span>'
                    '<span class="fv-brand-text" translate="no" style="font-size:13.5px;font-weight:800;letter-spacing:0.08em;color:#F3F4F6;line-height:1;display:inline-flex;align-items:center;">'
                    'FOLIOVERDICT'
                    '</span>'
                    '<span class="fv-live-dot" style="display:inline-block;width:6px;height:6px;border-radius:50%;background:#34D399;flex-shrink:0;" title="AMFI &amp; NSE Live Feeds Connected"></span>'
                    '</div>'
                ),
                unsafe_allow_html=True,
            )

        with col_nav:
            active_workspace = st.segmented_control(
                "Navigation",
                options=NAV_WORKSPACES,
                default=None if "active_workspace_nav" in st.session_state else st.session_state.get("last_active_workspace", NAV_WORKSPACES[0]),
                key="active_workspace_nav",
                on_change=_guard_workspace_nav,
                label_visibility="collapsed",
                selection_mode="single",
                width="content",
                wrap=False,
            )
            if not active_workspace:
                active_workspace = st.session_state.get("last_active_workspace", NAV_WORKSPACES[0])
            st.session_state["last_active_workspace"] = active_workspace

        with col_actions:
            with st.container(
                horizontal=True,
                wrap=False,
                horizontal_alignment="right",
                vertical_alignment="center",
                gap="small",
                key="fv_header_actions",
            ):
                popover_placeholder = st.empty()
                if st.button("", icon=":material/refresh:", key="quick_refresh_data", help="Refresh Live AMFI & NSE Feeds", width="content"):
                    st.cache_data.clear()
                    st.toast("Live feeds refreshed", icon=":material/check_circle:")
                    st.rerun()

    # 2. Main Workspace Container - STRICTLY IN PLACE BELOW THE NAVIGATION BAR
    workspace_container = st.container()

    peer_pool = st.session_state["peer_pool"]
    if peer_pool and active_workspace == NAV_WORKSPACES[0]:
        with workspace_container:
            skeleton_placeholder = st.empty()
            with skeleton_placeholder.container():
                st.markdown('<p class="section-kicker">Peer podium</p>', unsafe_allow_html=True)
                render_podium_skeleton(count=min(3, len(peer_pool)))
            metrics_frame, histories, warnings = _build_rated_pool(
                peer_pool,
                int(st.session_state["lookback_years"]),
                float(st.session_state["risk_free_rate"]) / 100,
            )
            skeleton_placeholder.empty()
    elif peer_pool:
        metrics_frame, histories, warnings = _build_rated_pool(
            peer_pool,
            int(st.session_state["lookback_years"]),
            float(st.session_state["risk_free_rate"]) / 100,
        )
    else:
        metrics_frame, histories, warnings = pd.DataFrame(), {}, []

    rated = rate_funds(metrics_frame, _current_weights())
    if bool(st.session_state.get("regulatory_apply_penalty")):
        from regulatory_intelligence import apply_illiquidity_penalty, default_liquidity_metadata
        if st.session_state.get("regulatory_liquidity_metadata") is None:
            st.session_state["regulatory_liquidity_metadata"] = default_liquidity_metadata(peer_pool)
        rated = apply_illiquidity_penalty(
            rated,
            st.session_state["regulatory_liquidity_metadata"],
            enabled=True,
            threshold_days=float(st.session_state["regulatory_penalty_threshold"]),
            max_penalty=float(st.session_state["regulatory_penalty_max"]),
        )
    feed_state = "LIVE" if histories and not warnings else "PARTIAL" if histories else "UNAVAILABLE"
    st.session_state["feed_state"] = feed_state

    # Populate top export popover with computed ratings
    with popover_placeholder:
        with st.popover("", icon=":material/picture_as_pdf:", help="Export 1-Page Institutional PDF Tear-Sheet", width="content"):
            _render_pdf_popover_content(rated, histories, _current_weights())

    with workspace_container:
        for warning in warnings:
            st.warning(warning)

        # Lazy conditional rendering (Zero DOM bloat with smooth 60fps view-entrance animation)
        st.markdown('<div class="fv-view-enter">', unsafe_allow_html=True)
        if active_workspace == NAV_WORKSPACES[0]:
            _render_mf_ratings_workspace(rated, histories, _current_weights(), peer_pool)
        elif active_workspace == NAV_WORKSPACES[1]:
            _render_simulators_workspace(peer_pool, _current_weights(), float(st.session_state["risk_free_rate"]) / 100)
        elif active_workspace == NAV_WORKSPACES[2]:
            _render_regulatory_workspace(peer_pool, rated, _current_weights(), float(st.session_state["risk_free_rate"]) / 100)
        elif active_workspace == NAV_WORKSPACES[3]:
            _render_stocks_workspace()
        elif active_workspace == NAV_WORKSPACES[4]:
            _render_metals_workspace(peer_pool, rated, histories, float(st.session_state["risk_free_rate"]) / 100)
        elif active_workspace == NAV_WORKSPACES[5]:
            _render_portfolio_audit_workspace(_current_weights(), float(st.session_state["risk_free_rate"]) / 100)
        elif active_workspace == NAV_WORKSPACES[6]:
            _render_search_and_pool()
        st.markdown('</div>', unsafe_allow_html=True)


def main() -> None:
    _initialize_session()
    with st.sidebar:
        _inject_styles()
    _dashboard_fragment()


if __name__ == "__main__":
    main()
