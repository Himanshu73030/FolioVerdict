# Task 3 Report: Term-adaptive opportunity ranking

## Status

Implemented `find_stock_opportunities` with four term-specific scoring maps,
intraday VWAP/RVOL/RSI scoring, sector/pattern/minimum-score filtering, stable
descending ranking, conviction verdicts, and the exact required output schema.
Unavailable batch data and per-source failures fall back safely; a fundamental
price can still produce a neutral structural result.

## Tests

- TDD red: the new tests initially failed collection because
  `find_stock_opportunities` was not yet defined.
- Required command:
  `/Users/himanshu-bhalala/coding/QuantStar/.venv/bin/python -m pytest tests/test_stock_finder.py -v`
  — **22 passed**.
- Full suite: **61 passed, 2 failed**:
  - `tests/test_portfolio_auditor.py::test_audit_and_rate_portfolio`
    (weighted score was 30.4; expected at least 40).
  - `tests/test_stock_engine.py::test_analyze_stock_single`
    (an existing horizon score was NaN).
- `git diff --check` passed.

## Self-review

- Synthetic tests verify medium- and long-term rankings can differ, the sector,
  pattern, and minimum-score filters, term validation, exact output columns,
  intraday indicators, and unavailable-data fallbacks.
- Intraday calculations use the latest available session; absent intraday bars
  receive a neutral technical score instead of misrepresenting daily data.
- Sorting is deterministic on ties, ticker failures are isolated by existing
  safe fetchers, and missing market price data returns the required empty schema.
- No unrelated source files were changed.

## Concerns

The full suite has the two failures listed above, in modules outside this task's
changed files. The focused stock-finder suite is green.

## Fix Round 1 Evidence

- Updated the ranking weight maps to the requested three-factor blends:
  Intraday 10/50/40, Short-Term 25/35/40, Medium-Term 45/25/30, and Long-Term
  70/15/15 (fundamental/technical/risk-reward).
- Added alias normalization for `Short-Term (Swing)`,
  `Short-Term / Swing (2–12 Weeks)`, and existing 1–12-week swing label forms.
  Aliases are verified to produce the same scores as canonical `Short-Term`;
  unknown terms continue to raise `ValueError`.
- TDD evidence: new map and alias checks initially failed against the previous
  maps/term validation; after the implementation, the focused checks passed.
- Required command:
  `/Users/himanshu-bhalala/coding/QuantStar/.venv/bin/python -m pytest tests/test_stock_finder.py -v`
  — **27 passed**.
- Updated the synthetic ranking fixture's risk/reward input so its medium- vs
  long-term ordering continues to exercise the newly specified weights.

The previously noted two failures in the unrelated portfolio-auditor and stock
engine test modules were not re-run in this fix round.
