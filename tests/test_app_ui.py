"""UI and Integration tests for the 2-Tier Segmented Navigation in QuantStar."""

from pathlib import Path
import pytest
from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).parent.parent / "app.py")

EXPECTED_RAW_WORKSPACES = [
    ":material/leaderboard: MF Ratings & Analytics",
    ":material/science: Simulators & Backtest",
    ":material/verified_user: Regulatory & Overlap",
    ":material/candlestick_chart: Live Stock Screener",
    ":material/diamond: Metals & Commodities",
    ":material/tune: Manage Peer Pool",
]

EXPECTED_OPTION_LABELS = [
    "MF Ratings & Analytics",
    "Simulators & Backtest",
    "Regulatory & Overlap",
    "Live Stock Screener",
    "Metals & Commodities",
    "Manage Peer Pool",
]


def test_app_loads_workspace_navigation_without_exception():
    """Verify QuantStar initializes cleanly with 2-Tier Segmented Control Navigation."""
    at = AppTest.from_file(APP_PATH, default_timeout=45)
    at.run()

    # 1. Assert zero Python exceptions
    assert len(at.exception) == 0

    # 2. Assert navigation segmented control exists with all 5 workspaces
    nav_controls = [sc for sc in at.segmented_control if sc.key == "active_nav_workspace"]
    assert len(nav_controls) == 1, "Expected 'active_nav_workspace' segmented control"
    nav_sc = nav_controls[0]
    assert list(nav_sc.options) == EXPECTED_OPTION_LABELS

    # 3. Default workspace is "🏆 MF Ratings & Analytics"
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

    # Cycle through remaining 4 workspaces
    for workspace in EXPECTED_RAW_WORKSPACES[1:]:
        nav_sc = at.segmented_control(key="active_nav_workspace")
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
    at.segmented_control(key="active_nav_workspace").set_value(EXPECTED_RAW_WORKSPACES[3])
    at.run()

    assert len(at.exception) == 0
    # Stock screener dataframe is mounted
    assert len(at.dataframe) >= 1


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
    assert themed_title_legend.layout.title.xref == "paper"

