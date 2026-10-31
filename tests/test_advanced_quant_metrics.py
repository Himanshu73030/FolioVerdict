import numpy as np
import pandas as pd

from quant_engine import (
    calculate_capture_ratios,
    calculate_drawdown_recovery,
    calculate_jensen_alpha_beta,
    calculate_rolling_beat_rate,
    calculate_ulcer_index,
)


def test_calculate_jensen_alpha_beta():
    dates = pd.date_range("2020-01-01", periods=24, freq="MS")
    benchmark = pd.Series([1.0, 1.02, 1.04, 1.06] * 6, index=dates)
    fund = pd.Series([1.0, 1.03, 1.05, 1.08] * 6, index=dates)

    result = calculate_jensen_alpha_beta(fund, benchmark, risk_free_rate=0.02)

    assert "beta" in result
    assert "jensens_alpha" in result
    assert result["beta"] > 0
    assert np.isfinite(result["jensens_alpha"])


def test_rolling_beat_rate_and_consistency_flag():
    fund = pd.Series(np.linspace(100, 180, 60), index=pd.date_range("2020-01-01", periods=60, freq="D"))
    peer_a = fund * 1.01
    peer_b = fund * 0.98
    peer_c = fund * 1.04

    result = calculate_rolling_beat_rate(fund, {"Fund A": peer_a, "Fund B": peer_b, "Fund C": peer_c})

    assert 0 <= result["beat_rate_pct"] <= 100
    assert "high_consistency" in result
    assert isinstance(result["high_consistency"], bool)


def test_capture_ratios_and_drawdown_recovery():
    benchmark = pd.Series([100, 102, 101, 105, 103, 106, 108], index=pd.date_range("2020-01-01", periods=7, freq="MS"))
    fund = pd.Series([100, 103, 102, 110, 108, 115, 114], index=benchmark.index)

    capture = calculate_capture_ratios(fund, benchmark)
    assert "upside_capture" in capture
    assert "downside_capture" in capture
    assert np.isfinite(capture["upside_capture"])
    assert np.isfinite(capture["downside_capture"])

    recovery = calculate_drawdown_recovery(fund)
    assert "recovery_days" in recovery
    assert "ulcer_index" in recovery
    assert np.isfinite(recovery["ulcer_index"])


def test_ulcer_index_calculation():
    nav = pd.Series([100, 90, 80, 95, 110], index=pd.date_range("2020-01-01", periods=5, freq="D"))

    result = calculate_ulcer_index(nav)

    assert np.isfinite(result)
    assert result >= 0
