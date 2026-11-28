"""Unit tests for metals_engine module and app integration."""

import numpy as np
import pandas as pd
import pytest

from metals_engine import (
    METAL_UNIVERSE,
    analyze_metals,
    compute_diversification_metrics,
    compute_gold_silver_ratio,
    fetch_metals_bundle,
    simulate_metal_allocation,
)
from icons import render_icon
from app import NAV_WORKSPACES


def test_icons_has_new_svgs():
    for name in ["gem", "scale", "shield", "pie_chart"]:
        svg = render_icon(name)
        assert "<svg" in svg
        assert "</svg>" in svg
        assert "viewBox=\"0 0 24 24\"" in svg


def test_nav_workspaces_has_metals():
    assert len(NAV_WORKSPACES) == 7
    assert NAV_WORKSPACES[4] == ":material/diamond: Metals"
    assert NAV_WORKSPACES[5] == ":material/account_balance_wallet: Portfolio"
    assert NAV_WORKSPACES[6] == ":material/tune: Pool"


def test_fetch_metals_bundle():
    bundle = fetch_metals_bundle(lookback_years=5)
    assert isinstance(bundle, dict)
    assert "prices" in bundle
    assert "usdinr" in bundle
    assert "latest_usdinr" in bundle
    assert "etf_prices" in bundle
    assert "nifty" in bundle
    assert bundle["latest_usdinr"] > 50.0

    prices = bundle["prices"]
    assert not prices.empty
    for name in METAL_UNIVERSE:
        assert f"{name.lower()}_usd" in prices.columns
        assert f"{name.lower()}_inr" in prices.columns
        assert (prices[f"{name.lower()}_inr"] > 0).all()


def test_analyze_metals():
    bundle = fetch_metals_bundle(lookback_years=5)
    analyzed = analyze_metals(bundle, lookback="3Y", rf_rate=0.068)
    assert isinstance(analyzed, pd.DataFrame)
    assert len(analyzed) == len(METAL_UNIVERSE)

    required_cols = [
        "Metal", "Role", "Unit", "price_inr", "price_usd", "day_change_pct",
        "cagr_inr", "cagr_usd", "fx_tailwind", "volatility", "sharpe",
        "max_drawdown", "rsi_14", "sma_50", "sma_200", "trend_regime",
        "nifty_corr", "rating_score", "action_signal",
    ]
    for col in required_cols:
        assert col in analyzed.columns

    for _, row in analyzed.iterrows():
        assert 0.0 <= row["rating_score"] <= 100.0
        assert row["action_signal"] in ["Strong Accumulate", "Accumulate", "Hold", "Trim / Caution"]
        assert row["trend_regime"] in ["Uptrend", "Correction", "Downtrend"]
        assert 0.0 <= row["rsi_14"] <= 100.0


def test_compute_gold_silver_ratio():
    bundle = fetch_metals_bundle(lookback_years=5)
    gsr = compute_gold_silver_ratio(bundle)
    assert isinstance(gsr, dict)
    assert np.isfinite(gsr["current_gsr"])
    assert 40.0 <= gsr["current_gsr"] <= 150.0
    assert 0.0 <= gsr["percentile_rank"] <= 100.0
    assert isinstance(gsr["valuation_zone"], str)
    assert not gsr["gsr_series"].empty


def test_compute_diversification_metrics():
    bundle = fetch_metals_bundle(lookback_years=5)
    div = compute_diversification_metrics(bundle)
    assert isinstance(div, dict)
    assert "correlation_matrix" in div
    assert "crash_months" in div
    assert "crash_alpha" in div

    corr = div["correlation_matrix"]
    assert not corr.empty
    assert "Nifty 50" in corr.columns
    assert "Gold (INR)" in corr.columns

    for val in np.diag(corr.to_numpy()):
        assert np.isclose(val, 1.0)


def test_simulate_metal_allocation():
    bundle = fetch_metals_bundle(lookback_years=5)
    sim = simulate_metal_allocation(
        bundle,
        equity_weight=80.0,
        gold_weight=15.0,
        silver_weight=5.0,
        industrial_weight=0.0,
        rebalance=True,
    )
    assert isinstance(sim, dict)
    assert "baseline" in sim
    assert "blend" in sim
    assert "delta" in sim
    assert "growth_baseline" in sim
    assert "growth_blend" in sim
    assert "drawdown_baseline" in sim
    assert "drawdown_blend" in sim

    b = sim["baseline"]
    d = sim["blend"]
    assert np.isfinite(b["cagr"])
    assert np.isfinite(d["cagr"])
    assert b["vol"] > 0
    assert d["vol"] > 0
    assert b["max_dd"] <= 0
    assert d["max_dd"] <= 0
    assert len(sim["growth_blend"]) == len(sim["growth_baseline"])


def test_metals_workspace_ui_full_interaction():
    """Verify all 3 Metals & Commodities sub-views and interactive widgets via AppTest."""
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    app_path = str(Path(__file__).parent.parent / "app.py")
    at = AppTest.from_file(app_path, default_timeout=60)
    at.run()
    assert len(at.exception) == 0

    # 1. Navigate to Metals
    nav_sc = [sc for sc in at.segmented_control if sc.key == "active_workspace_nav"][0]
    nav_sc.set_value(NAV_WORKSPACES[4])
    at.run()
    assert len(at.exception) == 0
    assert len(at.dataframe) >= 1

    # 2. Test Sub-View 2 (Diversification & Equity Crash Hedge)
    sub_sc = [sc for sc in at.segmented_control if sc.key == "metals_sub_toggle"][0]
    sub_sc.set_value("Diversification & Equity Crash Hedge")
    at.run()
    assert len(at.exception) == 0

    # 3. Test Sub-View 3 (Portfolio Blend Optimizer)
    sub_sc = [sc for sc in at.segmented_control if sc.key == "metals_sub_toggle"][0]
    sub_sc.set_value("Portfolio Blend Optimizer")
    at.run()
    assert len(at.exception) == 0

    # Test slider adjustments
    gold_sliders = [s for s in at.slider if s.key == "metals_gold_w"]
    assert len(gold_sliders) == 1
    gold_sliders[0].set_value(20)
    at.run()
    assert len(at.exception) == 0

    rebal_toggles = [t for t in at.toggle if t.key == "metals_blend_rebal"]
    assert len(rebal_toggles) == 1
    rebal_toggles[0].set_value(False)
    at.run()
    assert len(at.exception) == 0

