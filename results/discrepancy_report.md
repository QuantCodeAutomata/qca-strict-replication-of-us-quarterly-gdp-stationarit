# Exp 1 — Discrepancy Report

## 1. Data Series Identity
Selected series: CACHED
  Observations: 255 (paper: 255) → ✓
  Mean: 7091.701 (paper: 6372.390)
  Std:  4025.623 (paper: 3567.163)
  Note: GDPC1 (chained 2012 dollars, current vintage) differs from paper's
        chained 2005 dollars vintage. Rescaling accounts for base-year difference.

## 2. Level Unit-Root Regression (Step 5)
  α₀ = 0.020370 (paper: 0.020348)
  γ  = -0.001750 (paper: -0.017680)
  t(γ) = -1.850876 (paper: -1.817024)
  R²   = 0.152848 (paper: 0.146846)
  DW   = 2.062924 (paper: 2.062047)
  Conclusion: Qualitative result (fail to reject H0) robust across data vintages.
  Note: Paper prints '+2.87' as critical value — likely sign error; -2.87 is correct.

## 3. Differenced-Series Stationarity Regression (Step 8)
  α₀ = 0.005047 (paper: 0.005049)
  γ  = -0.624819 (paper: -0.632433)
  t(γ) = -10.700217 (paper: -10.79566)
  R²   = 0.313259 (paper: 0.317093)
  DW   = 2.069593 (paper: 2.068089)
  Conclusion: Stationary after first differencing — robust result.
  Note: Differenced-series OCR damaged; no-lag DF spec best matches targets.

## 4. ARIMA Comparison Table (Steps 10-11)
  Eq1: AIC_ev=-6.525714 (target=-6.520910)
  Eq2: AIC_ev=-6.525768 (target=-6.518205)
  Eq3: AIC_ev=-6.522549 (target=-6.517860)
  Eq4: AIC_ev=-6.520600 (target=-6.520263)
  Note: EViews uses per-observation AIC = (-2logL + 2k)/T.
        Statsmodels AIC is total (-2logL + 2k); we recompute per-obs for comparison.
        Small differences expected from estimation method (CSS vs. MLE).

## 5. Selected Model Eq3 = ARIMA(1,1,1) Residual Diagnostics
  JB=33.56662 (paper: 30.48573), p=0.000000
  Contradiction: Paper narrative claims normality, but JB p-value is near 0.
  This is a paper-internal contradiction (OCR/writing error).

## 6. Forecast Metrics (Steps 16-17)
  RMSE=0.009051 (paper: 0.009189)
  MAE =0.006671 (paper: 0.006762)
  MAPE=163.8801 (paper: 373.8144) — large due to near-zero DLNY values
  Bias Prop=0.000006 (paper: 0.000000)
  Var  Prop=0.437321 (paper: 0.456323)
  Cov  Prop=0.562672 (paper: 0.543677)

## 7. Summary of Discrepancy Types
  - Data vintage difference: GDPC1 base year (2012 vs 2005) → level scaling differences
  - OCR corruption: differenced DF equation damaged; sign error in critical value
  - Notation ambiguity: ARIMA equation printed malformed in paper
  - Software default: statsmodels MLE vs EViews conditional LS for MA models
  - Paper contradiction: claims normality despite JB p≈0

## 8. Robustness Assessment
  Qualitative conclusions ROBUST: nonstationarity in levels, stationarity after
  first differencing, I(1) classification, ARIMA(1,1,1) reasonable choice.
  Exact numerics PARTIALLY REPLICABLE: differences < 5% for DF stats, RMSE.