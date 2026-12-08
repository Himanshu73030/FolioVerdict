# FolioVerdict

Institutional Indian Mutual Fund Ratings, Multi-Horizon Stock Screener, Metals Macro Analytics, and Multi-Broker Portfolio Auditor built with Python and Streamlit.

---

## Prerequisites

- **Python 3.10+** (verified on Python 3.13.4)
- **pip** (for installing dependencies)
- Optional internet access for live AMFI/MFAPI (`api.mfapi.in`) and NSE/commodity (`yfinance`) feeds. Built-in offline fallback models keep all workspaces functional when external feeds are unreachable.

---

## Run Locally

### 1. First-Time Setup (Fresh Virtual Environment)

```bash
git clone <repository-url>
cd FolioVerdict
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Start the dashboard:

```bash
streamlit run app.py
```

### 2. Using the Existing `.venv` in This Workspace

If `.venv` is already set up in the repository directory:

```bash
.venv/bin/streamlit run app.py
```

Streamlit will launch the app at **`http://localhost:8501`**.

> If port `8501` is already in use, specify an alternate port:
> ```bash
> .venv/bin/streamlit run app.py --server.port 8502
> ```

---

## Workspaces Overview

FolioVerdict uses a single sticky top navigation bar (`app.py`) with 7 lazily loaded workspaces:

1. **Ratings**: Peer-relative Indian mutual fund scoring across `3Y Rolling Return`, `Sharpe`, `Sortino`, `Drawdown Protection`, and `Low Expense Ratio`, with `Conservative` / `Balanced` / `Aggressive` / `Custom` sidebar weights and 1-page institutional PDF tear-sheet export (`pdf_generator.py`).
2. **Simulate**: Historical SIP Step-Up compounding projector, FIFO post-tax redemption calculator, and rating backtester (`simulators.py`).
3. **Risk**: Portfolio liquidity stress tests, holdings overlap analytics, and Indian market-regime diagnostics (`regulatory_intelligence.py`).
4. **Stocks**: Live NSE watchlist screener with independent Intraday, Short-Term (Swing 1–12W), and Long-Term (3–5Y+) ratings plus ATR-based stop-loss and target levels (`stock_engine.py`).
5. **Metals**: Gold, Silver, and Copper pricing converted to INR, Gold-to-Silver Ratio valuation, cross-asset correlation, and equity + metals portfolio blend simulator (`metals_engine.py`).
6. **Portfolio**: Multi-broker `.xlsx`/`.xls`/`.csv` statement parser (Zerodha Console, Kite, Coin; Groww Stocks & Mutual Funds), parallel live asset rating, Regular-plan fee-leak detection, risk X-ray, FY 2026–27 tax-aware restructuring plan (`portfolio_auditor.py`), and a 1-click sample portfolio.
7. **Pool**: Manage the mutual fund peer pool and search live AMFI schemes (`data_fetcher.py`).

---

## Running Tests

Install `pytest` if you created a fresh environment (`pip install pytest`), then run the test suite from the repository root:

```bash
PYTHONPATH=. .venv/bin/pytest tests/ -v
```

Test modules in `tests/`:

- `tests/test_app_ui.py` — Streamlit `AppTest` navigation across all 7 workspaces, deselection guard, header actions, Plotly chart layout, and Portfolio Audit UI flows.
- `tests/test_portfolio_auditor.py` — Dynamic broker header detection, asset classification, parallel rating, tax notes, and before/after restructuring projections.
- `tests/test_metals_engine.py` — Commodity data bundle, Gold-to-Silver ratio, diversification metrics, and Metals UI interactions.
- `tests/test_stock_engine.py` — Ticker normalization, multi-horizon ratings, and batch watchlist evaluation.
- `tests/test_folioverdict_full.py` & `tests/test_advanced_quant_metrics.py` — Core factor ratings, Jensen alpha/beta, rolling beat rates, capture ratios, ulcer index, simulators, regulatory analytics, and PDF export.

---

## Project Structure

```text
FolioVerdict/
├── app.py                      # Main Streamlit application & UI workspaces
├── data_fetcher.py             # Cached MFAPI NAV fetching & offline fallbacks
├── quant_engine.py             # Risk-adjusted MF metrics & peer-relative rating engine
├── simulators.py               # SIP, FIFO post-tax, and Star-Rating backtest engines
├── regulatory_intelligence.py  # Liquidity, overlap, and market-regime analytics
├── stock_engine.py             # Multi-horizon NSE equity screener via yfinance
├── metals_engine.py            # Commodities INR pricing & hedge/blend analytics
├── portfolio_auditor.py        # Multi-broker parser, live rater & restructure engine
├── pdf_generator.py            # 1-page institutional PDF tear-sheet builder (fpdf2)
├── icons.py                    # Inline Lucide-style SVG icon registry
├── requirements.txt            # Python runtime dependencies (incl. openpyxl)
├── .streamlit/config.toml      # Dark theme & server runtime settings
└── tests/                      # Automated unit & AppTest UI suite
```

---

## Troubleshooting & Notes

- **Live Reload During Development**: `.streamlit/config.toml` sets `fileWatcherType = "none"` for runtime stability. Restart Streamlit after modifying source files, or start with `--server.fileWatcherType auto` for auto-reload.
- **Refreshing Cached Market Data**: Click the **Refresh** button in the top-right header bar inside the app to clear cached NAV/equity feeds and re-fetch latest quotes.
- **Excel Exports (`.xlsx`)**: Uploading Zerodha Console or Groww Excel statements in the **Portfolio** workspace relies on `openpyxl`, which is listed in `requirements.txt`.
