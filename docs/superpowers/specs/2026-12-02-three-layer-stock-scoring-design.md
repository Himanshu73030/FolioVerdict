# 3-Layer Institutional Stock Scoring & Pattern Engine Design

## Intent & Scope
Replace the generic scoring heuristics in `stock_finder.py` and `stock_engine.py` with a unified **3-Layer Institutional Scoring Engine** and surface a transparent, interactive breakdown across both **Stock Deep-Dive & Watchlist** and **Opportunity Finder** inside the `Stocks` workspace of `app.py`.

## Goals, Non-Goals & Constraints
### Goals
- **Layer 1 (`score_fundamentals_5_pillars`)**: Score stocks across 5 fundamental pillars (`0–100` total) using annual financial statements (`income_stmt`, `balance_sheet`, `cash_flow`) + `info`, with hard Red-Flag deductions and Financial Services/Banking exemptions.
- **Layer 2 (`score_technicals_4_categories`)**: Score daily OHLCV across 4 technical categories (`Trend 0–35`, `Momentum 0–25`, `Volume 0–25`, `Volatility 0–15`) using pure NumPy/Pandas/SciPy (no TA-Lib).
- **Layer 3 (`detect_patterns_and_candles`)**: Detect 6 classical chart patterns (`Cup and Handle`, `Ascending Triangle`, `Bullish Flag / Pennant`, `Double Bottom (W)`, `Inverse Head & Shoulders`, and bearish `Head & Shoulders` / `Double Top (M)`) plus 2 multi-candle confirmation triggers (`Bullish Engulfing`, `Morning Star`) with exact Plotly overlay coordinates and a `-25 pt` bearish `Avoid / Exit` override.
- **Term-Adaptive Scoring (`calculate_composite_stock_score`)**: Blend Fundamental, Technical, and Pattern+Candle scores per investment horizon, enforce bearish override & Downside Risk guardrail adjustment, and output 4 clean tiers: `Strong Buy`, `Buy`, `Hold / Watch`, `Avoid / Exit`.
- **UI Transparency**: Render the 3-Score Summary Strip, expandable 5-Pillar Fundamental Audit Card, Technical & Pattern Trigger Panel, ATR Stop/Target overlays, and expanded Opportunity Finder leaderboard columns (`ROCE (%)`, `OCF/PAT`, `Fund. Score`, `Tech. Score`, `Pattern + Candle`, `Red Flags`).

### Non-Goals & Anti-Goals
- No TA-Lib dependency, paid data feeds, or modifications outside the `Stocks` workspace.
- No emojis anywhere (`:material/...:` for Streamlit widgets, `icons.py` SVGs for HTML cards, `▲`/`▼`/`●` in dataframes).
- No crashes (`KeyError`, `ZeroDivisionError`, `NaN` propagation) when Yahoo Finance omits financial statement rows or in offline/synthetic test runs.
- No Yahoo Finance rate-limit storms from fetching 3 annual statements for 500 stocks upfront: annual financial statement pulls occur only in Stage 2 (shortlisted candidates `<= 60` in Extended mode, or up to `90` in Curated mode) and in Stock Deep-Dive watchlist stocks, disk-cached for 6 hours (`ttl=21600, persist="disk"`).

### Architectural Approach (Option B — Chosen)
Replace legacy rating strings (`Hold`, `Sell`, `Strong Sell`) and helper signatures outright in `stock_engine.py`, `stock_finder.py`, and their tests rather than keeping thin compatibility aliases that diverge from the 3-layer contract.

---

## Module Architecture & Interfaces

### 1. Financial Statement Loader (`stock_finder.py`)
- `fetch_stock_financials(symbol: str) -> dict[str, Any]` backed by `@st.cache_data(ttl=21600, persist="disk", show_spinner=False)` `_fetch_stock_financials_cached(symbol)`:
  - Fetches `yf.Ticker(symbol).info`, `.income_stmt`, `.balance_sheet`, `.cash_flow` defensively (only raising inside the cached call if `.info` AND all 3 statements fail completely so transient outages do not poison the 6-hour disk cache).
  - Normalizes statement DataFrames into clean row-label lookup helpers (case-insensitive matching across Yahoo row variations like `EBIT` / `Operating Income`, `Total Revenue`, `Net Income`, `Operating Cash Flow` / `Cash Flow From Continuing Operating Activities`, `Capital Expenditure` / `Free Cash Flow`, `Total Assets`, `Current Liabilities`, `Total Debt`, `Stockholders Equity`, `Pretax Income`, `Other Income Expense`).
- `fetch_financials_batch(symbols: list[str]) -> dict[str, dict[str, Any]]` via `ThreadPoolExecutor(max_workers=6)`.

### 2. Fundamental Scoring Engine (`score_fundamentals_5_pillars`)
```python
score_fundamentals_5_pillars(
    info: dict[str, Any],
    income_stmt: pd.DataFrame | None = None,
    balance_sheet: pd.DataFrame | None = None,
    cash_flow: pd.DataFrame | None = None,
    *,
    sector_pe_median: float | None = None,
    promoter_pledge_overrides: dict[str, float] | None = None,
    ticker: str | None = None,
) -> dict[str, Any]
```
- **Debt-to-Equity unit normalization**: Yahoo `.info["debtToEquity"]` is reported in percent (e.g., `150.0` = `1.5x` D/E), whereas `Total Debt / Stockholders Equity` on `balance_sheet` is a raw ratio (`1.5`). Normalize both to ratio `de_ratio` (`> 1.5`, `<= 0.5`, `<= 1.0`).
- **Financial Sector Detection**: `sector` containing `"financial"`, `"bank"`, or `"insurance"` sets `debt_exempt = True`.
- **5 Pillars (Total max = 100 pts before Red Flags)**:
  1. **Capital Efficiency (`0–25 pts`)**: `ROCE = EBIT / (Total Assets - Current Liabilities)` (multi-year average/latest when balance sheet provides both, fallback to `returnOnEquity`) + `ROE`. Full `25 pts` when `ROCE >= 15%` and `ROE >= 15%` consistently; smooth linear scaling below `15%`.
     - Red Flag (`-10 pts`): non-financial with `ROE > 15%` AND `de_ratio > 1.5` (`"Leveraged ROE Trap"`).
  2. **Growth & Margins (`0–25 pts`)**: 3Y Revenue CAGR, 3Y Net Profit CAGR, and `OPM = Operating Income / Total Revenue` across available annual columns (fallback to `.info` `revenueGrowth`, `earningsGrowth`, `operatingMargins`). Full `25 pts` for `>= 12%–15%` CAGR with `latest_opm >= prior_opm - 1.0%`.
     - Red Flag (`-10 pts`): `Other Income / Pretax Income > 25%` while `latest_opm < prior_opm` (`"Non-Core Profit Spike"`).
  3. **Cash Flow & Debt (`0–20 pts`)**: `OCF / PAT`, `FCF` (`Free Cash Flow` or `Operating Cash Flow - abs(CapEx)`), and `de_ratio`.
     - **Financials / Banks**: Auto-exempt from D/E and OCF/PAT penalties; `0–20 pts` re-weighted onto `ROE` (`>= 15%`) and `P/B` (`<= 3.0x`) quality.
     - **Non-Financials**: Full `20 pts` when `OCF/PAT >= 0.80`, `FCF > 0`, and `de_ratio <= 0.5` (partial credit up to `de_ratio <= 1.0`).
     - Red Flag (`-12 pts`): `Net Income > 0` alongside `OCF < 0` or `OCF/PAT < 0.50` (`"Weak Cash Conversion / Paper Profits"`).
  4. **Valuation (`0–15 pts`)**: `trailingPE` vs. `sector_pe_median` (computed cross-sectionally per sector in batch scans, with curated NSE sector P/E median fallback dictionary when called standalone) and `PEG = trailingPE / max(earnings_growth_pct, 1.0)`. For Financial Services / Banks / Asset-Heavy firms, score `priceToBook` relative to `ROE`. Full `15 pts` when `P/E <= sector_median` and `PEG <= 1.5` (or strong ROE-to-P/B value).
     - Red Flag (`-8 pts`): `trailingPE > 65` AND decelerating earnings growth (latest YoY PAT growth < prior or `< 10%`) (`"Stretched Valuation"`).
  5. **Governance (`0–15 pts`)**: `heldPercentInsiders` + `heldPercentInstitutions` + optional `promoter_pledge_pct` from `promoter_pledge_overrides` (default `0.0%` labeled `"Est / Unpledged"`).
     - Red Flag (`-15 pts`): `promoter_pledge_pct > 5.0%` (`"Promoter Pledge Risk"`).
- Clamp raw pillar sum minus red-flag deductions to `[0.0, 100.0]`. Return `fundamental_score`, `pillars`, `metrics`, `red_flags`, `red_flag_penalty`, `debt_exempt`.

### 3. High-Signal Technical Engine (`score_technicals_4_categories`)
```python
score_technicals_4_categories(df_daily: pd.DataFrame) -> dict[str, Any]
```
Computed on sanitized daily OHLCV (with `multi_level_index=False` for single-ticker pulls):
1. **Trend (`0–35 pts`)**: `EMA-20`, `SMA-50`, `SMA-200`, plus 10-bar slopes of `SMA-50` & `SMA-200`. `+15` for `CMP > SMA-200` with rising `SMA-200`; `+10` for `CMP > SMA-50 > SMA-200` (or recent Golden Cross); `+10` for `CMP > EMA-20` or clean bounce within `±2.5%` of rising `EMA-20`/`SMA-50`.
2. **Momentum (`0–25 pts`)**:
   - RSI (14): `+15` for `55 <= RSI <= 70`; `+9` for `45 <= RSI < 55`; `+4` for `70 < RSI <= 75`; `-10` exhaustion penalty if `RSI > 78` (category clamped `>= 0`).
   - MACD (12, 26, 9) & Divergence: `+10` for bullish MACD crossover/positive histogram above zero line OR bullish RSI divergence over last 20 bars near support.
3. **Volume (`0–25 pts`)**:
   - RVOL (`latest_vol / 20d_avg_vol`): up to `+15` for `RVOL >= 1.5x` on an up-close (full `15` at `>= 2.0x`, `11` at `1.5x–2.0x`).
   - OBV 20-day normalized linear slope: `+10` when OBV trends upward (`slope > 0`) during consolidation/breakout.
4. **Volatility (`0–15 pts`)**:
   - Bollinger Band Width `(Upper - Lower) / Middle` (20, 2): `+10` when current `BB_Width` sits in `<= 20th` percentile of its 126-day range.
   - ATR (14) Stop-Loss Discipline: compute `atr_stop_loss = max(0, support_level - 1.5 * ATR(14))` (fallback `CMP - 2.0 * ATR(14)`), and award `+5` when structural `R:R >= 2.0`.
- Return `technical_score (0–100)`, `categories` (`trend`, `momentum`, `volume`, `volatility`), `signals`, and boolean `triggers` dict for UI pills.

### 4. Classical Chart Pattern & Multi-Candle Engine (`detect_patterns_and_candles`)
```python
detect_patterns_and_candles(df_daily: pd.DataFrame) -> dict[str, Any]
```
Uses `scipy.signal.find_peaks` with `prominence` scaled by `1.5 * ATR(14)` (minimum `0.5 * ATR(14)` for short synthetic frames if needed? Let's scale `prominence = 1.5 * atr` and document cleanly; wait — check how `detect_patterns_and_candles` handles short frames `< 30` bars vs full 1Y 250-bar frames!).
- **Bullish Continuation (`0–80 pts`)**:
  1. `Cup and Handle`: 25–130 bar U-shaped base (`rim_diff <= 4%`, `12% <= depth <= 35%`) + shallow low-volume handle (`< 1/3` cup depth). Stop below handle low.
  2. `Ascending Triangle`: `>= 2` resistance highs within `<= 2%` variance + rising higher lows (`slope > 0`). Stop below latest higher low.
  3. `Bullish Flag / Pennant`: prior pole `>= +10%` in 10–25 bars + tight downward-drifting low-volume channel. Target = `breakout + flagpole_height`.
- **Bullish Reversal (`0–80 pts`)**:
  4. `Double Bottom (W)`: twin troughs within `±3.5%`, intervening peak `>= 6%` higher; stop below twin lows.
  5. `Inverse Head & Shoulders`: three troughs with center head deeper (`>= 4%`) than flanking shoulders + neckline break/approach on volume.
- **Bearish Reversal — Exit / Avoid Override**:
  6. `Head & Shoulders` (three peaks, center highest) OR `Double Top (M)` (twin peaks within `±3.5%`) breaking below neckline:
     - Sets `pattern_score = 0.0`, `bearish_override = True`, plots rose `#F43F5E` breakdown neckline in `overlay_geometry`.
- **Multi-Candle Triggers (`+20 pts` bonus when `bearish_override` is False and candle sits near `EMA-20`, `SMA-50`, or pattern support)**:
  - `Bullish Engulfing` (prior red engulfed by current green with `volume > 20d_avg_vol`).
  - `Morning Star` (3-candle sequence: large red -> small indecision body -> strong green closing above midpoint of candle 1).
- Returns `pattern_name`, `pattern_category`, `pattern_score (0–80)`, `candle_trigger`, `candle_bonus (0 or 20)`, `pattern_candle_score (0–100)`, `bearish_override (bool)`, `entry`, `stop_loss`, `target`, `risk_reward_ratio`, `overlay_geometry`, `rules_triggered`.

### 5. Term-Adaptive Final Score (`calculate_composite_stock_score`)
```python
calculate_composite_stock_score(
    fundamental_score: float,
    technical_score: float,
    pattern_score: float,
    investment_term: str,
    *,
    bearish_override: bool = False,
    downside_risk_score: float | None = None,
    risk_profile: str = "Balanced",
) -> dict[str, Any]
```
- Term weights:
  - `Long-Term`: `0.60 * Fundamental + 0.20 * Technical + 0.20 * Pattern`
  - `Medium-Term`: `0.45 * Fundamental + 0.30 * Technical + 0.25 * Pattern`
  - `Short-Term (Swing)`: `0.25 * Fundamental + 0.40 * Technical + 0.35 * Pattern`
  - `Intraday`: `0.10 * Fundamental + 0.55 * Intraday_Technical + 0.35 * Intraday_Pattern`
- Apply `-25.0` penalty when `bearish_override=True`.
- Apply Downside Risk guardrail adjustment (`safety_weight` `0.25` Conservative, `0.20` Balanced/Custom, `0.15` Aggressive when `downside_risk_score` is provided; if `bearish_override=True`, clamp verdict to `Avoid / Exit` regardless of residual score).
- Verdict mapping:
  - If `bearish_override`: `"Avoid / Exit"`
  - Else: `>= 80` -> `"Strong Buy"`, `>= 65` -> `"Buy"`, `>= 45` -> `"Hold / Watch"`, `< 45` -> `"Avoid / Exit"`.

### 6. `stock_engine.py` & `app.py` Integration
- `stock_engine.py`:
  - Uses `yf.download(..., auto_adjust=True, multi_level_index=False)` or `Ticker.history` + `fetch_stock_financials` from `stock_finder.py`.
  - `_generate_synthetic_stock_data` synthesizes clean annual `income_stmt`, `balance_sheet`, `cash_flow` alongside 5m/daily OHLCV and `.info` so offline/sandbox runs and `AppTest` exercise the full 5-pillar logic cleanly.
  - `score_to_rating(score, bearish_override=False)` outputs `Strong Buy`, `Buy`, `Hold / Watch`, `Avoid / Exit`.
  - `analyze_stock` attaches `fundamental_detail`, `technical_detail`, `pattern_detail`, `downside_risk` alongside `intraday`, `short_term`, `long_term`.
- `app.py`:
  - Shared UI decomposition components (`_render_3layer_score_strip`, `_render_5_pillar_audit_expander`, `_render_tech_pattern_triggers`) rendered in both **Stock Deep-Dive** and **Opportunity Finder Inspector**.
  - Opportunity Finder pattern filter updated to `["All patterns", "Bullish Continuation", "Bullish Reversal", "Bearish Reversal", "Structural fallback"]`.
  - Opportunity Finder leaderboard adds `ROCE (%)`, `OCF/PAT`, `Fund. Score`, `Tech. Score`, `Pattern + Candle`, and `Red Flags`.
  - Candlestick chart overlays `1.5x–2x ATR` Stop-Loss / Target lines, rose (`#F43F5E`) bearish breakdown neckline when `bearish_override` is active, and candle trigger marker when `Morning Star` / `Bullish Engulfing` fires.

### Decisions Left to the Builder
- Exact linear scaling curve slopes inside Pillars 1–4 below the full-credit thresholds (bounded `[0, max_pts]` smoothly).
- Curated NSE sector-median P/E fallback dictionary values when scoring single tickers outside batch scans.
- Exact UI layout grid density inside the 5-pillar expander and trigger pills while adhering to QuantStar dark-glass CSS and zero-emoji standards.
