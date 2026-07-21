
## Critical Bug Fix (2026-07-21)
- **Problem:** exp_2 evaluate_candidate_series called raw.asfreq("QS-OCT") on
  a Series that already had PeriodIndex("Q") returned by fetch_fred_series.
  This raised: ValueError: QS-OCT is not supported as period frequency.
- **Fix:** Removed the redundant asfreq call. fetch_fred_series already handles
  PeriodIndex conversion and slicing to 1947Q1-2010Q3. Simplified to raw.dropna().
- **Root cause:** pandas-datareader returns DatetimeIndex with QS-OCT offset for
  FRED quarterly data. fetch_fred_series converts to PeriodIndex(freq="Q") before
  returning. A second asfreq call is invalid on PeriodIndex.

## ARIMA Trend Parameterization
- Use trend="t" (not "c") for ARIMA(p,1,q) with constant in statsmodels >= 0.14.
- trend="c" raises ValueError for d>0 (constant eliminated by differencing).
- trend="t" adds linear trend to undifferenced = constant in differenced = drift.

## Current Achieved vs Paper Targets (70/70 tests pass)
- Level t(gamma) = -1.8509 (paper -1.817, delta +1.9%)
- Diff  t(gamma) = -10.700 (paper -10.796, delta -0.9%)
- DLNY lag-1 AC = 0.3752  (paper 0.368, delta +2.0%)
- Eq3 RMSE      = 0.009051 (paper 0.009189, delta -1.5%)
- Eq3 MAE       = 0.006671 (paper 0.006762, delta -1.3%)
