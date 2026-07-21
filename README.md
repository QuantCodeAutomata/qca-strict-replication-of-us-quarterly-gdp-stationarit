# Strict Replication of US Quarterly GDP Stationarity Diagnosis and ARIMA Model Selection (1947Q1–2010Q3)

## Overview
This repository replicates the core empirical workflow from a paper on US quarterly GDP
time-series analysis, including:
- Unit-root (Dickey-Fuller) testing on GDP levels and log-differenced series
- ARIMA candidate model estimation and selection
- Residual diagnostics and forecast-error statistics

A second experiment audits the reproducibility of the paper's conclusions under
alternative data vintages, software parameterizations, and forecast methods.

## Repository Structure
```
data/         — GDP series acquisition from FRED via pandas-datareader
src/          — Core implementations (ADF regressions, ARIMA, metrics)
exp/          — Experiment scripts (exp_1 strict replication, exp_2 audit)
tests/        — pytest tests covering src and exp modules
results/      — Output tables, figures, RESULTS.md
```

## Setup
```bash
pip install pandas numpy scipy statsmodels matplotlib seaborn pandas-datareader
```

## Running Experiments
```bash
# Strict replication
python exp/exp_1_strict_replication.py

# Reproducibility audit
python exp/exp_2_reproducibility_audit.py

# Tests
pytest tests/ -v
```

## Key Targets (from paper)
| Statistic | Target |
|-----------|--------|
| Observations | 255 |
| Mean GDP | 6372.390 |
| Level DF t-stat | -1.817 |
| Diff DF t-stat | -10.796 |
| ARIMA(1,1,1) AIC | -6.5179 |
| RMSE | 0.009189 |

## Data Source
Real GDP (GDPC1), seasonally adjusted annual rate, billions of chained 2005 dollars,
US Bureau of Economic Analysis via FRED.
