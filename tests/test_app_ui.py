"""UI and Integration tests for the Streamlit app using AppTest."""

from pathlib import Path
import pytest
from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).parent.parent / "app.py")


def test_app_loads_all_six_tabs_without_exception():
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=45)

    # 1. Assert zero exceptions
    assert len(at.exception) == 0

    # 2. Assert 6 tabs exist with correct titles
    assert len(at.tabs) == 6
    tab_labels = [t.label for t in at.tabs]
    expected_labels = [
        "Live Ratings Leaderboard",
        "Manage Peer Pool & Search",
        "Visual Analytics",
        "Investor Simulators",
        "Portfolio & Regulatory Intelligence",
        "Multi-Horizon Stock Screener",
    ]
    assert tab_labels == expected_labels

    # 3. Assert sidebar controls exist
    assert at.sidebar is not None
    assert len(at.sidebar.slider) >= 5  # 5 factor weights + risk free rate


def test_stock_screener_tab_elements():
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=45)

    assert len(at.exception) == 0
    # Check that dataframes are rendered (podium, leaderboard, stock screener)
    assert len(at.dataframe) >= 2
