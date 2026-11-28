"""Unit and integration tests for portfolio_auditor.py."""

import io
import pandas as pd
import pytest

from portfolio_auditor import (
    _detect_header_row,
    audit_and_rate_portfolio,
    classify_asset,
    compute_before_after_projections,
    generate_restructure_plan,
    get_sample_portfolio,
    parse_broker_files,
)


def test_classify_asset_etf():
    ac, plan, ticker = classify_asset("Nippon India ETF Gold BeES", "GOLDBEES", "INF732E01037")
    assert ac == "Gold/Silver ETF"
    assert plan == "N/A"
    assert ticker == "GOLDBEES.NS"

    ac, plan, ticker = classify_asset("Nippon India Nifty 50 BeES ETF", "NIFTYBEES", "INF732E01011")
    assert ac == "Index/Other ETF"
    assert plan == "N/A"
    assert ticker == "NIFTYBEES.NS"


def test_classify_asset_equity():
    ac, plan, ticker = classify_asset("Reliance Industries Limited", "RELIANCE", "INE002A01018")
    assert ac == "Equity"
    assert plan == "N/A"
    assert ticker == "RELIANCE.NS"

    # Test Groww name lookup without ticker
    ac, plan, ticker = classify_asset("Tata Consultancy Services Limited", "", "INE467B01029")
    assert ac == "Equity"
    assert ticker == "TCS.NS"


def test_classify_asset_mutual_fund():
    ac, plan, name = classify_asset("Parag Parikh Flexi Cap Fund - Direct Growth", "122639", "INF879O01027")
    assert ac == "Mutual Fund"
    assert plan == "Direct"

    ac, plan, name = classify_asset("SBI Bluechip Fund - Regular Plan - Growth", "119551", "INF200K01123")
    assert ac == "Mutual Fund"
    assert plan == "Regular"


def test_dynamic_header_detection_zerodha_console():
    # Build dataframe with 12 metadata rows followed by true table
    rows = [["Zerodha Broking Limited", None, None, None, None, None, None]]
    rows.append(["Client ID: AB1234", None, None, None, None, None, None])
    for i in range(10):
        rows.append([f"Metadata info {i}", None, None, None, None, None, None])

    # Header row at index 12
    rows.append(["Symbol", "ISIN", "Quantity Available", "Average Price", "Previous Closing Price", "Quantity Long Term", "Unrealized P&L"])
    rows.append(["RELIANCE", "INE002A01018", "50", "2500.0", "2800.0", "50", "15000.0"])
    rows.append(["TCS", "INE467B01029", "20", "3800.0", "4100.0", "20", "6000.0"])
    rows.append(["Total", None, None, None, None, None, "21000.0"])

    df_raw = pd.DataFrame(rows)
    idx, fmt = _detect_header_row(df_raw)
    assert idx == 12
    assert "zerodha" in fmt


def test_parse_broker_files_csv():
    csv_content = """Kite Holdings Report
Date: 2026-11-20
Instrument,Qty.,Avg. cost,LTP,Cur. val,P&L
INFY,30,1700.0,1850.0,55500.0,4500.0
TATAMOTORS,40,700.0,800.0,32000.0,4000.0
Total,,,,87500.0,8500.0
"""
    stream = io.BytesIO(csv_content.encode("utf-8"))
    stream.name = "kite_holdings.csv"

    parsed = parse_broker_files([stream])
    assert not parsed.empty
    assert len(parsed) == 2
    assert "INFY.NS" in parsed["symbol_or_scheme"].values
    assert "TATAMOTORS.NS" in parsed["symbol_or_scheme"].values
    assert parsed["portfolio_weight_pct"].sum() == pytest.approx(100.0, abs=0.5)


def test_get_sample_portfolio():
    sample = get_sample_portfolio()
    assert not sample.empty
    assert len(sample) == 11
    assert "RELIANCE.NS" in sample["symbol_or_scheme"].values
    assert "GOLDBEES.NS" in sample["symbol_or_scheme"].values
    assert sample["portfolio_weight_pct"].sum() == pytest.approx(100.0, abs=0.5)
    # Check Regular plan exists
    regular_rows = sample[sample["plan_type"] == "Regular"]
    assert len(regular_rows) >= 1


def test_audit_and_rate_portfolio():
    sample = get_sample_portfolio()
    audit_res = audit_and_rate_portfolio(sample, rf_rate=0.068, max_workers=4)

    rated = audit_res["rated_holdings"]
    telemetry = audit_res["telemetry"]
    plan = audit_res["restructure_plan"]

    assert not rated.empty
    assert len(rated) == 11
    assert "quality_score" in rated.columns
    assert "rating_label" in rated.columns

    # Check telemetry
    assert telemetry["total_value"] > 500000.0
    assert 40.0 <= telemetry["weighted_score"] <= 90.0
    assert telemetry["annual_fee_leak"] > 0.0  # Regular plan fee leak flagged

    # Check flags
    flag_types = [f["type"] for f in telemetry["flags"]]
    assert "FEE_LEAK_REGULAR" in flag_types

    # Check restructure plan
    assert not plan.empty
    verdicts = plan["verdict"].tolist()
    assert "SWITCH TO DIRECT" in verdicts
    assert "TRIM" in verdicts or "ACCUMULATE" in verdicts


def test_restructure_plan_tax_notes():
    sample = get_sample_portfolio()
    # Vodafone Idea has negative unrealized pnl in sample
    plan = generate_restructure_plan(sample, risk_profile="Balanced")
    assert not plan.empty

    idea_rows = plan[plan["holding"] == "IDEA.NS"]
    if not idea_rows.empty:
        assert "Tax-Loss Harvesting" in idea_rows.iloc[0]["tax_impact"]

    reg_rows = plan[plan["verdict"] == "SWITCH TO DIRECT"]
    assert len(reg_rows) >= 1
    assert "Switch to Direct Growth" in reg_rows.iloc[0]["rationale"]


def test_before_after_projections():
    sample = get_sample_portfolio()
    audit_res = audit_and_rate_portfolio(sample, rf_rate=0.068, max_workers=4)
    rated = audit_res["rated_holdings"]
    plan = audit_res["restructure_plan"]

    projections = compute_before_after_projections(rated, plan)
    assert projections["score_after"] >= projections["score_before"]
    assert projections["fee_savings"] > 0


def test_classify_asset_zerodha_special_instruments():
    # SGB variants: -GB suffix, SGB prefix, IN00 ISIN + SGB (even with Sector == DEBT)
    ac, plan, ident = classify_asset("SGBFEB32IV-GB", "SGBFEB32IV-GB", "IN0020230184", sector="DEBT", sheet_name="Equity")
    assert ac == "Gold / SGB"
    assert plan == "N/A"
    assert ident == "SGBFEB32IV-GB"

    ac2, _, _ = classify_asset("SGBDEC30", "SGBDEC30", "IN0020220144")
    assert ac2 == "Gold / SGB"

    ac3, _, _ = classify_asset("Sovereign Gold Bond", "2029SGB", "IN0020210111")
    assert ac3 == "Gold / SGB"

    # G-Sec / T-Bill variants: -GS suffix, TBILL, Sector == DEBT with IN00 ISIN
    ac_gs, plan_gs, ident_gs = classify_asset("738GS2027-GS", "738GS2027-GS", "IN0020220037", sector="DEBT", sheet_name="Equity")
    assert ac_gs == "Debt / G-Sec"
    assert plan_gs == "N/A"
    assert ident_gs == "738GS2027-GS"

    ac_tb, _, _ = classify_asset("182DTBILL", "182DTBILL", "IN0020240011")
    assert ac_tb == "Debt / G-Sec"

    ac_debt_in00, _, _ = classify_asset("91D270325", "91D270325", "IN0020240029", sector="DEBT")
    assert ac_debt_in00 == "Debt / G-Sec"

    # Gold & Silver Mutual Fund FoF: must classify as Mutual Fund, NOT Equity/ETF .NS
    ac_fof, plan_fof, ident_fof = classify_asset(
        "EDELWEISS GOLD AND SILVER ETF FOF",
        "EDELWEISS GOLD AND SILVER ETF FOF",
        "INF754K01OZ5",
        sheet_name="Mutual Funds",
    )
    assert ac_fof == "Mutual Fund"
    assert plan_fof == "Direct"
    assert ".NS" not in ident_fof


def _build_zerodha_3sheet_workbook() -> io.BytesIO:
    """Build a realistic 3-sheet Zerodha Console .xlsx (Equity + Mutual Funds + duplicate Combined)."""
    eq_headers = [
        "", "Symbol", "ISIN", "Sector", "Quantity Available", "Quantity Discrepant",
        "Quantity Long Term", "Quantity Pledged (Margin)", "Quantity Pledged (Loan)",
        "Average Price", "Previous Closing Price", "Unrealized P&L", "Unrealized P&L Pct.",
    ]
    # 16 rows on Equity (11 stocks/ETFs + 4 SGBs + 1 G-Sec) totaling invested=429896, current=515361
    # Includes pledged qty row to verify Avail + Discrepant + Margin + Loan
    eq_rows = [
        ["", "RELIANCE", "INE002A01018", "ENERGY", 20, 0, 20, 10, 0, 2500.0, 2850.0, 10500.0, 14.0],         # inv 75000, cur 85500
        ["", "TCS", "INE467B01029", "IT", 10, 0, 10, 0, 0, 3500.0, 4100.0, 6000.0, 17.14],                 # inv 35000, cur 41000
        ["", "HDFCBANK", "INE040A01034", "FINANCIAL", 30, 0, 30, 0, 0, 1500.0, 1750.0, 7500.0, 16.67],     # inv 45000, cur 52500
        ["", "INFY", "INE009A01021", "IT", 25, 0, 25, 0, 0, 1400.0, 1800.0, 10000.0, 28.57],               # inv 35000, cur 45000
        ["", "ICICIBANK", "INE090A01021", "FINANCIAL", 40, 0, 40, 0, 0, 900.0, 1200.0, 12000.0, 33.33],    # inv 36000, cur 48000
        ["", "ITC", "INE154A01025", "FMCG", 100, 0, 100, 0, 0, 360.0, 260.0, -10000.0, -27.78],           # inv 36000, cur 26000
        ["", "LT", "INE018A01030", "INFRA", 10, 0, 10, 0, 0, 2800.0, 3600.0, 8000.0, 28.57],               # inv 28000, cur 36000
        ["", "SBIN", "INE062A01020", "FINANCIAL", 30, 0, 30, 0, 0, 600.0, 800.0, 6000.0, 33.33],           # inv 18000, cur 24000
        ["", "SUNPHARMA", "INE044A01036", "PHARMA", 15, 0, 15, 0, 0, 1200.0, 1800.0, 9000.0, 50.0],        # inv 18000, cur 27000
        ["", "BHARTIARTL", "INE397D01024", "TELECOM", 0, 2, 10, 8, 5, 1000.0, 1500.0, 7500.0, 50.0],       # qty=15, inv 15000, cur 22500
        ["", "NIFTYBEES", "INF204KB14I2", "ETF", 100, 0, 100, 0, 0, 210.0, 260.0, 5000.0, 23.81],          # inv 21000, cur 26000
        ["", "SGBFEB32IV-GB", "IN0020230184", "DEBT", 2, 0, 2, 0, 0, 6263.0, 7800.0, 3074.0, 24.54],       # inv 12526, cur 15600
        ["", "SGBJUN31I-GB", "IN0020230077", "DEBT", 2, 0, 2, 0, 0, 5926.0, 7600.0, 3348.0, 28.25],        # inv 11852, cur 15200
        ["", "SGBSEP31II-GB", "IN0020230119", "DEBT", 2, 0, 2, 0, 0, 5923.0, 7500.0, 3154.0, 26.63],       # inv 11846, cur 15000
        ["", "SGBDEC30-GB", "IN0020220144", "DEBT", 2, 0, 2, 0, 0, 5359.0, 7500.0, 4282.0, 39.95],         # inv 10718, cur 15000
        ["", "738GS2027-GS", "IN0020220037", "DEBT", 200, 0, 200, 0, 0, 104.77, 105.305, 107.0, 0.51],     # inv 20954, cur 21061
    ]
    # 8 rows on Mutual Funds totaling invested=300000, current=350000
    mf_headers = [
        "", "Symbol", "ISIN", "Quantity Available", "Quantity Discrepant",
        "Quantity Long Term", "Quantity Pledged (Margin)", "Quantity Pledged (Loan)",
        "Average Price", "Previous Closing Price", "Unrealized P&L", "Unrealized P&L Pct.",
    ]
    mf_rows = [
        ["", "PARAG PARIKH FLEXI CAP FUND - DIRECT PLAN", "INF879O01027", 1000, 0, 1000, 0, 0, 60.0, 75.0, 15000.0, 25.0],       # inv 60000, cur 75000
        ["", "HDFC FLEXI CAP FUND - DIRECT PLAN", "INF179K01BE2", 50, 0, 50, 0, 0, 800.0, 960.0, 8000.0, 20.0],                   # inv 40000, cur 48000
        ["", "QUANT FLEXI CAP FUND - DIRECT PLAN", "INF966L01689", 500, 0, 500, 0, 0, 80.0, 94.0, 7000.0, 17.5],                  # inv 40000, cur 47000
        ["", "KOTAK FLEXICAP FUND - DIRECT PLAN", "INF174K01LS2", 500, 0, 500, 0, 0, 70.0, 80.0, 5000.0, 14.29],                  # inv 35000, cur 40000
        ["", "UTI FLEXI CAP FUND - DIRECT PLAN", "INF789F01XA5", 100, 0, 100, 0, 0, 250.0, 280.0, 3000.0, 12.0],                  # inv 25000, cur 28000
        ["", "MIRAE ASSET LARGE CAP FUND - DIRECT PLAN", "INF769K01AX2", 250, 0, 250, 0, 0, 100.0, 112.0, 3000.0, 12.0],          # inv 25000, cur 28000
        ["", "PGIM INDIA FLEXI CAP FUND - DIRECT PLAN", "INF663L01FG1", 1000, 0, 1000, 0, 0, 35.0, 39.0, 4000.0, 11.43],          # inv 35000, cur 39000
        ["", "EDELWEISS GOLD AND SILVER ETF FOF", "INF754K01OZ5", 2000, 0, 2000, 0, 0, 20.0, 22.5, 5000.0, 12.5],                 # inv 40000, cur 45000
    ]

    # Combined tab duplicates all 24 rows, with Zerodha's "Unrealize P&L Pct." typo and no Quantity Long Term
    comb_headers = [
        "", "Symbol", "ISIN", "Sector", "Quantity Available", "Quantity Discrepant",
        "Quantity Pledged (Margin)", "Quantity Pledged (Loan)",
        "Average Price", "Previous Closing Price", "Unrealized P&L", "Unrealize P&L Pct.",
    ]
    comb_rows = [
        r[:6] + r[7:] for r in eq_rows
    ] + [
        [r[0], r[1], r[2], "", r[3], r[4], r[6], r[7], r[8], r[9], r[10], r[11]] for r in mf_rows
    ]

    meta_eq = [[""] * len(eq_headers) for _ in range(19)]
    meta_eq[0][1] = "Zerodha Broking Limited"
    meta_mf = [[""] * len(mf_headers) for _ in range(19)]
    meta_mf[0][1] = "Zerodha Broking Limited"
    meta_comb = [[""] * len(comb_headers) for _ in range(19)]
    meta_comb[0][1] = "Zerodha Broking Limited"

    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        pd.DataFrame(meta_eq + [eq_headers] + eq_rows).to_excel(writer, sheet_name="Equity", index=False, header=False)
        pd.DataFrame(meta_mf + [mf_headers] + mf_rows).to_excel(writer, sheet_name="Mutual Funds", index=False, header=False)
        pd.DataFrame(meta_comb + [comb_headers] + comb_rows).to_excel(writer, sheet_name="Combined", index=False, header=False)
    buf.seek(0)
    buf.name = "holdings-NJF639.xlsx"
    return buf


def test_zerodha_3sheet_no_double_counting_and_special_instruments(monkeypatch):
    buf = _build_zerodha_3sheet_workbook()
    parsed = parse_broker_files([buf])

    # 1. Exactly 24 holdings, zero duplicate ISINs
    assert len(parsed) == 24
    assert parsed["isin"].nunique() == 24

    # 2. Exact totals preserved (not doubled to 17.31L)
    assert parsed["invested_value"].sum() == pytest.approx(729896.0, abs=1.0)
    assert parsed["current_value"].sum() == pytest.approx(865361.0, abs=1.0)

    # 3. Pledged + discrepant quantity accounted for (BHARTIARTL: 0 avail + 2 disc + 8 margin + 5 loan = 15)
    bharti = parsed[parsed["isin"] == "INE397D01024"].iloc[0]
    assert bharti["quantity"] == 15.0
    assert bharti["invested_value"] == pytest.approx(15000.0, abs=0.01)
    assert bharti["current_value"] == pytest.approx(22500.0, abs=0.01)
    assert bharti["long_term_qty"] == 10.0

    # 4. Special instrument classification
    sgbs = parsed[parsed["symbol_or_scheme"].str.endswith("-GB")]
    assert len(sgbs) == 4
    assert set(sgbs["asset_class"]) == {"Gold / SGB"}

    gsec = parsed[parsed["symbol_or_scheme"] == "738GS2027-GS"]
    assert len(gsec) == 1
    assert gsec.iloc[0]["asset_class"] == "Debt / G-Sec"

    fof = parsed[parsed["isin"] == "INF754K01OZ5"]
    assert len(fof) == 1
    assert fof.iloc[0]["asset_class"] == "Mutual Fund"

    # 5. Audit & rate without sending SGB / G-Sec to stock_engine, and preserve baseline prices on invalid quotes
    called_tickers: list[str] = []

    def fake_analyze_stock(ticker: str):
        called_tickers.append(ticker)
        # Return invalid/zero live quote for RELIANCE to test no overwrite; positive live for TCS
        if ticker == "TCS.NS":
            return {
                "ticker": ticker,
                "current_price": 4200.0,
                "is_live_feed": True,
                "sector": "Information Technology",
                "long_term": {"score": 80.0, "rating": "Strong Buy", "signals": {"pe_ratio": 28.0, "roe": 45.0}},
            }
        return {
            "ticker": ticker,
            "current_price": 0.0 if ticker == "RELIANCE.NS" else float("nan"),
            "is_live_feed": True,
            "sector": "Diversified",
            "long_term": {"score": 65.0, "rating": "Buy", "signals": {"pe_ratio": 22.0, "roe": 16.0}},
        }

    monkeypatch.setattr("portfolio_auditor.analyze_stock", fake_analyze_stock)

    audit_res = audit_and_rate_portfolio(parsed, rf_rate=0.068, max_workers=4)
    rated = audit_res["rated_holdings"]
    telemetry = audit_res["telemetry"]

    # SGBs, G-Sec, and Gold/Silver FoF must NEVER be routed to stock_engine
    for forbidden in ("SGBFEB32IV-GB", "SGBFEB32IV-GB.NS", "738GS2027-GS", "738GS2027-GS.NS", "EDELWEISS GOLD AND SILVER ETF FOF"):
        assert forbidden not in called_tickers

    # RELIANCE must NOT have its baseline Previous Closing Price overwritten with 0.0
    rel_row = rated[rated["isin"] == "INE002A01018"].iloc[0]
    assert rel_row["current_price"] == 2850.0
    assert rel_row["current_value"] == 85500.0

    # TCS updated with live finite positive quote
    tcs_row = rated[rated["isin"] == "INE467B01029"].iloc[0]
    assert tcs_row["current_price"] == 4200.0
    assert tcs_row["current_value"] == 42000.0

    # SGB & G-Sec preserved Zerodha baseline prices
    sgb_rated = rated[rated["asset_class"] == "Gold / SGB"]
    assert len(sgb_rated) == 4
    assert (sgb_rated["quality_score"] >= 60.0).all()
    assert sgb_rated["current_value"].sum() == pytest.approx(60800.0, abs=0.01)

    gsec_rated = rated[rated["asset_class"] == "Debt / G-Sec"]
    assert len(gsec_rated) == 1
    assert gsec_rated.iloc[0]["current_value"] == pytest.approx(21061.0, abs=0.01)

    # Gold & Silver allocation combines 4 SGBs (60,800) + Edelweiss Gold & Silver FoF (45,000) = 105,800 (~12.2%)
    assert telemetry["allocations"]["Gold & Silver"] > 10.0
    assert telemetry["allocations"]["Debt/Cash"] > 2.0
    # Metals hedge underweight flag must NOT fire since Gold & Silver > 5%
    assert "METALS_HEDGE_UNDERWEIGHT" not in [f["type"] for f in telemetry["flags"]]


def test_combined_sole_sheet_and_cross_broker_dedup():
    # Single-sheet "Combined" workbook should still be parsed
    comb_headers = ["Symbol", "ISIN", "Quantity Available", "Average Price", "Previous Closing Price"]
    comb_rows = [["RELIANCE", "INE002A01018", 20, 2500.0, 2800.0]]
    buf_comb = io.BytesIO()
    with pd.ExcelWriter(buf_comb, engine="openpyxl") as writer:
        pd.DataFrame([comb_headers] + comb_rows).to_excel(writer, sheet_name="Combined", index=False, header=False)
    buf_comb.seek(0)
    buf_comb.name = "combined_only.xlsx"

    parsed_comb = parse_broker_files([buf_comb])
    assert len(parsed_comb) == 1
    assert parsed_comb.iloc[0]["symbol_or_scheme"] == "RELIANCE.NS"

    # Cross-upload deduplication: Kite CSV (no ISIN, no long_term_qty) + Console xlsx (has ISIN + long_term_qty)
    kite_csv = io.BytesIO(b"Instrument,Qty.,Avg. cost,LTP,Cur. val\nRELIANCE,20,2500.0,2800.0,56000.0\n")
    kite_csv.name = "kite.csv"

    console_headers = ["Symbol", "ISIN", "Quantity Available", "Quantity Long Term", "Average Price", "Previous Closing Price"]
    console_rows = [["RELIANCE", "INE002A01018", 20, 15, 2500.0, 2800.0]]
    buf_console = io.BytesIO()
    with pd.ExcelWriter(buf_console, engine="openpyxl") as writer:
        pd.DataFrame([console_headers] + console_rows).to_excel(writer, sheet_name="Equity", index=False, header=False)
    buf_console.seek(0)
    buf_console.name = "console.xlsx"

    # Even when Kite is uploaded first, Console row with long_term_qty should be preferred
    deduped = parse_broker_files([kite_csv, buf_console])
    assert len(deduped) == 1
    assert deduped.iloc[0]["long_term_qty"] == 15.0
    assert deduped.iloc[0]["isin"] == "INE002A01018"


def test_app_ui_renders_24_zerodha_holdings_without_duplicates(monkeypatch):
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    buf = _build_zerodha_3sheet_workbook()
    parsed = parse_broker_files([buf])
    assert len(parsed) == 24

    # Keep stock quotes deterministic (preserve baseline Previous Closing Price)
    def fake_analyze_stock(ticker: str):
        return {
            "ticker": ticker,
            "current_price": 0.0,
            "is_live_feed": False,
            "sector": "Diversified",
            "long_term": {"score": 70.0, "rating": "Buy", "signals": {"pe_ratio": 22.0, "roe": 18.0}},
        }

    monkeypatch.setattr("portfolio_auditor.analyze_stock", fake_analyze_stock)

    app_path = str(Path(__file__).parent.parent / "app.py")
    at = AppTest.from_file(app_path, default_timeout=45)
    at.session_state["audited_raw_holdings"] = parsed
    at.run()
    at.segmented_control(key="active_workspace_nav").set_value(":material/account_balance_wallet: Portfolio")
    at.run()

    assert len(at.exception) == 0
    md_text = "\n".join(m.value for m in at.markdown)
    assert "24 Active Holdings" in md_text
    assert "₹8,65,361" in md_text

    # Verify Unified Asset Ledger dataframe has 24 unique rows
    ledger_df = at.dataframe[-1].value
    assert len(ledger_df) == 24
    assert ledger_df["Symbol / Code"].nunique() == 24


