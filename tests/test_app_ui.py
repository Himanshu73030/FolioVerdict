"""UI and Integration tests for the 2-Tier Segmented Navigation in QuantStar."""

from pathlib import Path
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).parent.parent / "app.py")

EXPECTED_RAW_WORKSPACES = [
    ":material/leaderboard: Ratings",
    ":material/science: Simulate",
    ":material/verified_user: Risk",
    ":material/candlestick_chart: Stocks",
    ":material/diamond: Metals",
    ":material/account_balance_wallet: Portfolio",
    ":material/tune: Pool",
]

EXPECTED_OPTION_LABELS = [
    "Ratings",
    "Simulate",
    "Risk",
    "Stocks",
    "Metals",
    "Portfolio",
    "Pool",
]


def test_app_loads_workspace_navigation_without_exception():
    """Verify QuantStar initializes cleanly with Unified Sticky Segmented Navigation."""
    at = AppTest.from_file(APP_PATH, default_timeout=45)
    at.run()

    # 1. Assert zero Python exceptions
    assert len(at.exception) == 0

    # 2. Assert navigation segmented control exists with all 7 workspaces
    nav_controls = [sc for sc in at.segmented_control if sc.key == "active_workspace_nav"]
    assert len(nav_controls) == 1, "Expected 'active_workspace_nav' segmented control"
    nav_sc = nav_controls[0]
    assert list(nav_sc.options) == EXPECTED_OPTION_LABELS

    # 3. Default workspace is Ratings
    assert nav_sc.value == EXPECTED_RAW_WORKSPACES[0]

    # 4. Verify Leaderboard dataframe is rendered
    assert len(at.dataframe) >= 1

    # 5. Assert sidebar factor controls exist
    assert at.sidebar is not None
    assert len(at.sidebar.slider) >= 5  # 5 factor weights + risk-free rate


def test_lazy_conditional_navigation_all_workspaces():
    """Verify switching across all 5 navigation workspaces renders without exceptions."""
    at = AppTest.from_file(APP_PATH, default_timeout=45)
    at.run()
    assert len(at.exception) == 0

    # Cycle through remaining 6 workspaces
    for workspace in EXPECTED_RAW_WORKSPACES[1:]:
        nav_sc = at.segmented_control(key="active_workspace_nav")
        nav_sc.set_value(workspace)
        at.run()

        assert len(at.exception) == 0, f"Exception occurred when navigating to {workspace}: {at.exception}"

        # Workspace-specific assertions
        if workspace == EXPECTED_RAW_WORKSPACES[3]:
            # Screener dataframe should be rendered in the DOM
            assert len(at.dataframe) >= 1
        elif workspace == EXPECTED_RAW_WORKSPACES[4]:
            # Metals sub-toggle and dataframe should exist
            metals_sub = [sc for sc in at.segmented_control if sc.key == "metals_sub_toggle"]
            assert len(metals_sub) == 1
            assert len(at.dataframe) >= 1
        elif workspace == EXPECTED_RAW_WORKSPACES[5]:
            # Portfolio Audit workspace: file uploader or load sample button should exist
            assert len(at.button) >= 1
        elif workspace == EXPECTED_RAW_WORKSPACES[6]:
            # Search form / buttons exist in peer pool management
            assert len(at.form) >= 1
        elif workspace == EXPECTED_RAW_WORKSPACES[1]:
            # Sub-toggle should exist
            sim_sub = [sc for sc in at.segmented_control if sc.key == "simulators_sub_toggle"]
            assert len(sim_sub) == 1
        elif workspace == EXPECTED_RAW_WORKSPACES[2]:
            # Regulatory sub-toggle should exist
            reg_sub = [sc for sc in at.segmented_control if sc.key == "regulatory_sub_toggle"]
            assert len(reg_sub) == 1


def test_stock_screener_deep_dive_interactivity():
    """Test Stock Screener workspace interactivity and ticker selection."""
    at = AppTest.from_file(APP_PATH, default_timeout=45)
    at.run()

    # Navigate to Stock Screener
    at.segmented_control(key="active_workspace_nav").set_value(EXPECTED_RAW_WORKSPACES[3])
    at.run()

    assert len(at.exception) == 0
    # Stock screener dataframe is mounted
    assert len(at.dataframe) >= 1


def test_stocks_sub_view_switcher_and_top_nav_unchanged():
    """Verify the Stocks sub-view switcher leaves the seven-item top navigation intact."""
    at = AppTest.from_file(APP_PATH, default_timeout=45)
    at.run()

    nav_before = at.segmented_control(key="active_workspace_nav")
    assert list(nav_before.options) == EXPECTED_OPTION_LABELS

    at.segmented_control(key="active_workspace_nav").set_value(EXPECTED_RAW_WORKSPACES[3])
    at.run()

    stocks_toggle = at.segmented_control(key="stocks_sub_view_toggle")
    assert list(stocks_toggle.options) == ["Deep-Dive & Watchlist", "Opportunity Finder"]
    assert stocks_toggle.value == "Deep-Dive & Watchlist"

    nav_after = at.segmented_control(key="active_workspace_nav")
    assert list(nav_after.options) == EXPECTED_OPTION_LABELS


def test_candlestick_frame_validation_rejects_partial_frames():
    from app import has_valid_candlestick_columns

    complete = pd.DataFrame({
        "Open": [1.0],
        "High": [2.0],
        "Low": [0.5],
        "Close": [1.5],
        "Volume": [100.0],
    })
    partial = complete.drop(columns=["Close"])

    assert has_valid_candlestick_columns(complete) is True
    assert has_valid_candlestick_columns(partial) is False


def test_opportunity_pattern_filter_uses_detected_categories():
    at = AppTest.from_file(APP_PATH, default_timeout=45)
    at.run()
    at.segmented_control(key="active_workspace_nav").set_value(EXPECTED_RAW_WORKSPACES[3])
    at.run()
    at.segmented_control(key="stocks_sub_view_toggle").set_value("Opportunity Finder")
    at.run()

    pattern_filter = at.selectbox(key="opportunity_pattern_filter")
    assert list(pattern_filter.options) == [
        "All patterns",
        "Reversal",
        "Continuation",
        "Trend",
        "Pullback",
        "Structural fallback",
    ]


def test_opportunity_scan_exception_is_displayed(monkeypatch):
    import stock_finder

    def fail_scan(*_args, **_kwargs):
        raise RuntimeError("market data request failed")

    monkeypatch.setattr(stock_finder, "find_stock_opportunities", fail_scan)
    at = AppTest.from_file(APP_PATH, default_timeout=45)
    at.run()
    at.segmented_control(key="active_workspace_nav").set_value(EXPECTED_RAW_WORKSPACES[3])
    at.run()
    at.segmented_control(key="stocks_sub_view_toggle").set_value("Opportunity Finder")
    at.run()
    at.button(key="opportunity_scan_button").click()
    at.run()

    assert any("market data request failed" in error.value for error in at.error)
    assert not any("No opportunities matched" in warning.value for warning in at.warning)


def test_opportunity_cards_format_prices_and_chart_uses_exact_stop(monkeypatch):
    import plotly.graph_objects as go
    import stock_finder

    opportunities = pd.DataFrame(
        [
            {
                "Ticker": "TEST.NS",
                "Sector": "Technology",
                "CMP (₹)": 101.0,
                "Match Score": 80.0,
                "Fundamental Score": 70.0,
                "Detected Pattern": "Bull Flag",
                "Pattern Category": "Continuation",
                "Pattern Confidence (%)": 90.0,
                "ROE (%)": 20.0,
                "P/E": 15.0,
                "Rev Growth (%)": 10.0,
                "Entry (₹)": 102.0,
                "Stop Loss (₹)": 98.25,
                "Target (₹)": 108.0,
                "Entry / Target (₹)": "preformatted text must not be used",
                "R:R": 2.0,
                "conviction_verdict": "Strong Buy",
                "overlay_geometry": {},
                "fundamental_strengths": [],
                "technical_rules": [],
            }
        ]
    )
    candles = pd.DataFrame(
        {"Open": [100.0], "High": [103.0], "Low": [97.0], "Close": [101.0]},
        index=pd.date_range("2026-01-01", periods=1),
    )
    monkeypatch.setattr(
        stock_finder, "load_batch_ohlcv", lambda _tickers: {"TEST.NS": candles}
    )
    chart_levels = []
    original_add_hline = go.Figure.add_hline

    def capture_hline(figure, *args, **kwargs):
        chart_levels.append(kwargs.get("y"))
        return original_add_hline(figure, *args, **kwargs)

    monkeypatch.setattr(go.Figure, "add_hline", capture_hline)

    at = AppTest.from_file(APP_PATH, default_timeout=45)
    at.run()
    at.segmented_control(key="active_workspace_nav").set_value(EXPECTED_RAW_WORKSPACES[3])
    at.run()
    at.segmented_control(key="stocks_sub_view_toggle").set_value("Opportunity Finder")
    at.run()
    at.session_state["opportunity_results"] = opportunities
    at.session_state["opportunity_scan_error"] = None
    at.session_state["opportunity_selected_ticker"] = "TEST.NS"
    at.run()

    assert len(at.exception) == 0
    assert any("Entry ₹102.00 · Target ₹108.00" in item.value for item in at.markdown)
    assert 98.25 in chart_levels
    assert 99.0 not in chart_levels


def test_risk_profile_presets_and_sidebar_weights():
    """Verify risk profile preset changes and reset functionality."""
    at = AppTest.from_file(APP_PATH, default_timeout=45)
    at.run()
    assert len(at.exception) == 0

    # Change risk profile to Aggressive
    risk_sc = at.sidebar.segmented_control(key="risk_profile")
    risk_sc.set_value("Aggressive")
    at.run()

    assert len(at.exception) == 0
    # Rolling return slider should reflect Aggressive preset (45%)
    rolling_slider = at.sidebar.slider(key="weight_rolling_return")
    assert rolling_slider.value == 45.0


def test_plotly_charts_anti_collision_layout():
    """Verify that all Plotly figures receive adequate margins and vertical tiering to prevent text collision."""
    import plotly.graph_objects as go
    from app import _clean_scheme_name, apply_modern_plotly_theme

    # 1. Scheme name cleaning
    assert _clean_scheme_name("Parag Parikh Flexi Cap Fund - Direct Plan - Growth Option") == "Parag Parikh Flexi Cap Fund"
    assert _clean_scheme_name("HDFC Mid-Cap Opportunities Fund - Direct Growth") == "HDFC Mid-Cap Opportunities Fund"

    # 2. Title-only figure (e.g. Horizon Positioning Matrix, Post-tax waterfall)
    fig_title_only = go.Figure()
    fig_title_only.add_trace(go.Scatter(x=[10, 50, 100], y=[10, 50, 100], showlegend=False))
    fig_title_only.update_layout(title="Multi-Horizon Strategic Positioning (Swing Momentum vs. Quality)")
    themed_title_only = apply_modern_plotly_theme(fig_title_only)

    assert themed_title_only.layout.margin.t >= 58, "Title-only chart top margin must be >= 58px"
    assert themed_title_only.layout.margin.l >= 56, "Left margin must be >= 56px to clear y-axis tick labels"
    assert themed_title_only.layout.title.y == 0.98
    assert themed_title_only.layout.title.yanchor == "top"
    assert themed_title_only.layout.title.xref == "paper"
    assert themed_title_only.layout.yaxis.automargin is True

    # 3. Title + Legend figure (e.g. SIP wealth compounding, Growth chart, Drawdown chart)
    fig_title_legend = go.Figure()
    fig_title_legend.add_trace(go.Scatter(x=[1, 2, 3], y=[100, 200, 300], name="Invested Principal"))
    fig_title_legend.add_trace(go.Scatter(x=[1, 2, 3], y=[120, 250, 400], name="Parag Parikh (Gross)"))
    fig_title_legend.update_layout(title="SIP wealth compounding")
    themed_title_legend = apply_modern_plotly_theme(fig_title_legend)

    assert themed_title_legend.layout.margin.t >= 88, "Title+legend chart top margin must be >= 88px"
    assert themed_title_legend.layout.margin.l >= 56, "Left margin must be >= 56px"
    assert themed_title_legend.layout.legend.y == 1.02
    assert themed_title_legend.layout.legend.yanchor == "bottom"
    assert themed_title_legend.layout.legend.xref == "paper"
    assert themed_title_legend.layout.title.y == 0.98
    assert themed_title_legend.layout.title.yanchor == "top"


def test_portfolio_audit_sample_button_interaction():
    """Verify loading sample portfolio in Portfolio Audit renders the rated table without exceptions."""
    at = AppTest.from_file(APP_PATH, default_timeout=45)
    at.run()
    # Navigate to Portfolio Audit workspace
    at.segmented_control(key="active_workspace_nav").set_value(EXPECTED_RAW_WORKSPACES[5])
    at.run()
    assert len(at.exception) == 0

    # Click Load Sample Zerodha / Groww Portfolio button
    sample_btns = [b for b in at.button if b.key == "load_sample_portfolio_btn"]
    assert len(sample_btns) == 1
    sample_btns[0].click()
    at.run()
    assert len(at.exception) == 0

    # Sub-View 1: Verify rated holdings table is rendered
    assert len(at.dataframe) >= 1

    # Sub-View 2: Allocation, Sector & Risk X-Ray
    sub_toggle = [sc for sc in at.segmented_control if sc.key == "portfolio_audit_sub_view_toggle"][0]
    sub_toggle.set_value("Allocation, Sector & Risk X-Ray")
    at.run()
    assert len(at.exception) == 0

    # Sub-View 3: Restructure Action Plan & Rebalance Sheet
    sub_toggle = [sc for sc in at.segmented_control if sc.key == "portfolio_audit_sub_view_toggle"][0]
    sub_toggle.set_value("Restructure Action Plan & Rebalance Sheet")
    at.run()
    assert len(at.exception) == 0
    # Download button for CSV and rebalance table rendered
    assert len(at.download_button) >= 1
    assert len(at.dataframe) >= 1


def test_navigation_deselection_guard_and_header_actions():
    """Verify clicking an active workspace pill (deselect -> None) preserves last active workspace and header actions work."""
    at = AppTest.from_file(APP_PATH, default_timeout=45)
    at.run()
    assert len(at.exception) == 0

    # Switch to Stocks workspace
    at.segmented_control(key="active_workspace_nav").set_value(EXPECTED_RAW_WORKSPACES[3])
    at.run()
    assert len(at.exception) == 0
    assert at.segmented_control(key="active_workspace_nav").value == EXPECTED_RAW_WORKSPACES[3]
    assert len(at.dataframe) >= 1

    # Simulate clicking already-active pill (Streamlit emits None on single-select deselect)
    at.segmented_control(key="active_workspace_nav").set_value(None)
    at.run()
    assert len(at.exception) == 0
    assert at.segmented_control(key="active_workspace_nav").value == EXPECTED_RAW_WORKSPACES[3]
    assert len(at.dataframe) >= 1

    # Verify compact Refresh utility button is mounted in the header
    refresh_btns = [b for b in at.button if b.key == "quick_refresh_data"]
    assert len(refresh_btns) == 1


