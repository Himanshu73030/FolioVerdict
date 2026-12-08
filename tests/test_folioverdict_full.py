"""Comprehensive integration tests for FolioVerdict engines."""

import numpy as np
import pandas as pd
import pytest

from data_fetcher import fetch_scheme_history, get_default_peer_group
from pdf_generator import generate_fund_tearsheet_pdf
from quant_engine import calculate_fund_metrics, normalize_weights, rate_funds
from regulatory_intelligence import (
    apply_illiquidity_penalty,
    compute_holdings_overlap,
    compute_sebi_liquidity_scores,
    default_holdings_for_peer_pool,
    default_liquidity_metadata,
)
from simulators import calculate_post_tax_takehome, run_star_trap_backtest, simulate_sip
from stock_engine import DEFAULT_WATCHLIST, analyze_stock, analyze_watchlist


def test_quant_engine_rating_pipeline():
    peer_pool = get_default_peer_group()
    assert len(peer_pool) == 6

    # Build metrics
    rows = []
    for fund in peer_pool:
        res = fetch_scheme_history(fund["scheme_code"], 5)
        m = calculate_fund_metrics(res["history"]["nav"])
        m.update({
            "scheme_code": fund["scheme_code"],
            "scheme_name": fund["scheme_name"],
            "expense_ratio": fund["expense_ratio"],
        })
        rows.append(m)

    df_metrics = pd.DataFrame(rows)
    weights = {"rolling_return": 25, "sharpe": 25, "sortino": 20, "max_drawdown": 20, "expense_ratio": 10}
    norm_w = normalize_weights(weights)
    assert np.isclose(sum(norm_w.values()), 1.0)

    rated = rate_funds(df_metrics, weights)
    assert len(rated) == 6
    assert "composite_score" in rated.columns
    assert "star_rating" in rated.columns
    assert "star_display" in rated.columns
    assert (rated["composite_score"] >= 0).all() and (rated["composite_score"] <= 100).all()
    assert (rated["star_rating"] >= 1).all() and (rated["star_rating"] <= 5).all()


def test_simulators_sip_and_post_tax():
    res = fetch_scheme_history(122639, 5)
    lots, trajectory, summary = simulate_sip(
        res["history"],
        monthly_sip=10000,
        step_up_pct=10.0,
        sip_day=5,
        years=5,
    )
    assert not lots.empty
    assert summary["gross_corpus"] > summary["total_invested"]
    assert np.isfinite(summary["pre_tax_xirr"])

    post_tax = calculate_post_tax_takehome(
        lots,
        valuation_date=summary["valuation_date"],
        final_nav=summary["final_nav"],
        expense_ratio=0.58,
        exit_load_pct=1.0,
        exit_load_days=365,
        gross_corpus=summary["gross_corpus"],
        portfolio_trajectory=trajectory,
    )
    assert post_tax["net_take_home_corpus"] <= summary["gross_corpus"]
    assert post_tax["net_take_home_corpus"] > 0
    assert np.isfinite(post_tax["post_tax_xirr"])
    assert "ledger" in post_tax


def test_regulatory_intelligence_pipeline():
    peer_pool = get_default_peer_group()
    meta = default_liquidity_metadata(peer_pool)
    scored = compute_sebi_liquidity_scores(meta)
    assert len(scored) == len(peer_pool)
    assert "liquidity_score" in scored.columns
    assert (scored["liquidity_score"] >= 0).all() and (scored["liquidity_score"] <= 100).all()

    holdings = default_holdings_for_peer_pool(peer_pool)
    overlap = compute_holdings_overlap(holdings)
    assert not overlap.empty
    # Diagonal should be 100%
    for f in overlap.index:
        assert np.isclose(overlap.loc[f, f], 100.0)


def test_pdf_tearsheet_generation():
    peer_pool = get_default_peer_group()
    res = fetch_scheme_history(peer_pool[0]["scheme_code"], 5)
    metrics = calculate_fund_metrics(res["history"]["nav"])
    metrics.update({
        "scheme_code": peer_pool[0]["scheme_code"],
        "scheme_name": peer_pool[0]["scheme_name"],
        "expense_ratio": peer_pool[0]["expense_ratio"],
    })
    rated = rate_funds(pd.DataFrame([metrics]), {"rolling_return": 25, "sharpe": 25, "sortino": 20, "max_drawdown": 20, "expense_ratio": 10})

    pdf_bytes = generate_fund_tearsheet_pdf(
        fund_row=rated.iloc[0],
        peer_df=rated,
        nav_df=res["history"],
        weights={"rolling_return": 25, "sharpe": 25, "sortino": 20, "max_drawdown": 20, "expense_ratio": 10},
    )
    assert isinstance(pdf_bytes, bytes)
    assert len(pdf_bytes) > 5000  # valid PDF file size
    assert pdf_bytes.startswith(b"%PDF")
