# Stock Opportunity Finder Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an investment-term-aware NSE Opportunity Finder with fundamental quality, chart-pattern detection, and annotated technical charting to the existing Stocks workspace.

**Architecture:** Keep the existing watchlist deep-dive intact behind a new segmented sub-switcher. Add a cached, testable `stock_finder.py` engine for universe loading, fundamentals, pattern detection, and ranking; render its cards, leaderboard, and Plotly chart inspector in a new app fragment.

**Tech Stack:** Python, Streamlit, Pandas, NumPy, SciPy, yfinance 1.8+, Plotly.

**Spec:** Pasted implementation specification in attachment `Pasted text #1.txt`, supplied by the user.

## Global Constraints

- Use no emojis in UI strings, tables, or chart titles.
- Preserve the unified top navigation at exactly seven workspaces.
- Use the native system font stack and tabular numerals.
- Format Indian rupees through `format_inr` with `₹`, `L`, and `Cr`.
- Use lazy imports in the active Stocks sub-view branch.
- Wrap live/re-ranking UI in `@st.fragment`.
- Use `@st.cache_data(ttl=1800, persist="disk")` for OHLCV and `ttl=21600` for fundamentals.
- Use yfinance chunk downloads of 15-20 tickers and graceful empty/error fallbacks.
- Apply `config={"displayModeBar": False, "responsive": True}` to Plotly charts.
- Keep banking and financial stocks exempt from debt-to-equity penalties.
- Add no seventh top-header pill; use only the Stocks sub-switcher.

## Review Focus

- Intraday terminal data is short or unavailable: return a safe neutral setup instead of a traceback, tested in `test_stock_finder.py`.
- Fundamental fields contain `None`, zero, or strings: normalized scoring must remain finite and bounded, tested in `test_score_fundamentals_bounds`.
- Financial-sector symbols: debt-to-equity must not reduce the quality score unfairly, tested in `test_financial_sector_de_exemption`.
- Pattern geometry: return finite entry, stop, target, and positive R:R values when a pattern is detected, tested in `test_detect_chart_patterns_geometry`.
- Filter edge cases: required pattern, sector, min score, and custom symbols must exclude or include deterministically, tested in `test_find_stock_opportunities_filters`.

---

### Task 1: Fundamental and universe engine foundations

**Files:**
- Create: `stock_finder.py`
- Test: `tests/test_stock_finder.py`

**Interfaces:**
- Consumes: yfinance daily OHLCV and `.info`, SciPy `find_peaks`, Streamlit cache decorators.
- Produces:
  - `NSE_UNIVERSE: list[str]`
  - `format_stock_ticker(ticker: str) -> str`
  - `load_batch_ohlcv(symbols: list[str]) -> dict[str, pd.DataFrame]`
  - `fetch_stock_fundamentals(symbol: str) -> dict[str, Any]`
  - `score_fundamentals(info: dict[str, Any]) -> dict[str, Any]`

- [ ] **Step 1: Write failing tests for ticker normalization, bounded fundamental scoring, financial-sector debt exemption, and empty market data.**

```python
def test_format_stock_ticker():
    assert format_stock_ticker(" reliance ") == "RELIANCE.NS"
    assert format_stock_ticker("TCS.NS") == "TCS.NS"


def test_score_fundamentals_bounds():
    score = score_fundamentals({"returnOnEquity": 0.224, "trailingPE": 28.1})
    assert 0 <= score["fundamental_score"] <= 100


def test_financial_sector_de_exemption():
    normal = score_fundamentals({"sector": "Industrials", "debtToEquity": 240.0, "returnOnEquity": 0.15})
    financial = score_fundamentals({"sector": "Financial Services", "debtToEquity": 240.0, "returnOnEquity": 0.15})
    assert financial["fundamental_score"] >= normal["fundamental_score"]


def test_load_batch_ohlcv_empty_input():
    assert load_batch_ohlcv([]) == {}
```

- [ ] **Step 2: Run `pytest tests/test_stock_finder.py -v`; verify it fails because `stock_finder` or interfaces do not exist.**

- [ ] **Step 3: Implement `stock_finder.py` foundations with a 35+ ticker NSE universe, safe ticker formatting, chunked cached daily downloads, cached fundamentals via `ThreadPoolExecutor`, and normalized fundamental scoring.**

- [ ] **Step 4: Run `pytest tests/test_stock_finder.py -v`; verify foundation tests pass.**

### Task 2: Algorithmic chart-pattern detector

**Files:**
- Modify: `stock_finder.py`
- Modify: `tests/test_stock_finder.py`

**Interfaces:**
- Produces: `detect_chart_patterns(df: pd.DataFrame) -> dict[str, Any]`
- Optional result keys: `pattern_name`, `pattern_category`, `confidence_score`, `entry`, `stop_loss`, `target`, `risk_reward_ratio`, `overlay_geometry`, `rules_triggered`, `structure_label`.

- [ ] **Step 1: Add synthetic OHLCV tests for a flat range/downtrend fallback and finite double-bottom geometry.**

```python
def test_detect_chart_patterns_geometry():
    frame = make_double_bottom_frame()
    result = detect_chart_patterns(frame)
    assert result["entry"] > 0
    assert result["stop_loss"] > 0
    assert result["target"] > result["entry"]
    assert result["risk_reward_ratio"] > 0
    assert set(result["overlay_geometry"]) >= {"pivot_points", "resistance_line", "support_line"}
```

- [ ] **Step 2: Run `pytest tests/test_stock_finder.py -v`; verify geometry tests fail before implementation.**

- [ ] **Step 3: Implement SciPy peak/trough detection, ATR-scaled prominence, and highest-confidence detection for double bottom, ascending triangle, bull flag/VCP, golden cross, support pullback, and structural fallbacks.**

- [ ] **Step 4: Run `pytest tests/test_stock_finder.py -v`; verify pattern tests pass.**

### Task 3: Term-adaptive opportunity ranking

**Files:**
- Modify: `stock_finder.py`
- Modify: `tests/test_stock_finder.py`

**Interfaces:**
- Produces: `find_stock_opportunities(investment_term: str, filters: dict[str, Any] | None = None, universe: list[str] | None = None) -> pd.DataFrame`
- Required output columns: `Ticker`, `Sector`, `CMP (₹)`, `Match Score`, `Fundamental Score`, `Detected Pattern`, `Pattern Confidence (%)`, `ROE (%)`, `P/E`, `Rev Growth (%)`, `Entry / Target (₹)`, `R:R`, `conviction_verdict`, `overlay_geometry`, `fundamental_strengths`, `technical_rules`.

- [ ] **Step 1: Add tests that medium/long-term weights rank differently and that sector, pattern, and minimum-score filters apply.**

```python
def test_find_stock_opportunities_filters():
    frame = find_stock_opportunities("Medium-Term", {"sector": ["Financial Services"], "min_match_score": 70})
    assert frame.empty or set(frame["Sector"].unique()) <= {"Financial Services"}


def test_find_stock_opportunities_term_validation():
    with pytest.raises(ValueError):
        find_stock_opportunities("Unknown-Term")
```

- [ ] **Step 2: Run `pytest tests/test_stock_finder.py -v`; verify ranking tests fail before implementation.**

- [ ] **Step 3: Implement term-adaptive weight maps, intraday VWAP/RVOL/RSI support, filtered sorted ranking, conviction verdicts, and safe partial-result behavior.**

- [ ] **Step 4: Run `pytest tests/test_stock_finder.py -v`; verify ranking tests pass.**

### Task 4: Stocks sub-view integration and chart inspector

**Files:**
- Modify: `app.py`
- Modify: `icons.py`
- Modify: `tests/test_app_ui.py`

**Interfaces:**
- App imports `format_inr` already existing locally; cards and charts must call it for trade levels.
- App exposes segmented-control keys `stocks_sub_view_toggle` and `opportunity_investment_term`.
- Opportunity UI calls `find_stock_opportunities` only from inside `@st.fragment`.

- [ ] **Step 1: Add AppTest assertions for a `stocks_sub_view_toggle` with exactly two options and a default of `Deep-Dive & Watchlist`.**

```python
def test_stocks_sub_view_switcher():
    at = AppTest.from_file(APP_PATH, default_timeout=45)
    at.run()
    at.segmented_control(key="active_workspace_nav").set_value(EXPECTED_RAW_WORKSPACES[3])
    at.run()
    stocks_toggle = at.segmented_control(key="stocks_sub_view_toggle")
    assert list(stocks_toggle.options) == ["Deep-Dive & Watchlist", "Opportunity Finder"]
```

- [ ] **Step 2: Run the targeted test; verify it fails because the sub-switcher is absent.**

- [ ] **Step 3: Add inline `radar`, `crosshair`, `git_branch`, and `building_2` SVG paths to `icons.py`.**

- [ ] **Step 4: Wrap the Stocks workspace dispatch in `@st.fragment`, add the sub-switcher, and render the existing `_render_stock_screener` only for Deep-Dive.**

- [ ] **Step 5: Implement the Opportunity Finder progressive UI: term pills, quick filters, cached scan trigger, top-three cards, leaderboard, and Plotly candlestick inspector with exact geometry lines and tags.**

- [ ] **Step 6: Run `pytest tests/test_app_ui.py -k "stocks_sub_view_switcher or stock_screener_deep_dive_interactivity" -v`; verify both pass.**

### Task 5: Targeted verification and browser smoke test

**Files:**
- No new source files.
- Run existing tests plus Streamlit app.

- [ ] **Step 1: Run `pytest tests/test_stock_finder.py tests/test_stock_engine.py tests/test_app_ui.py -v`; verify no regressions.**

- [ ] **Step 2: Start `streamlit run app.py --server.port 8501` and verify the app responds on port 8501.**

- [ ] **Step 3: Verify with browser or AppTest that the top nav remains exactly seven pills, switching sub-views stays inside Stocks, term changes rerank the fragment, and selecting a stock renders a chart without exceptions or emoji UI copy.**
