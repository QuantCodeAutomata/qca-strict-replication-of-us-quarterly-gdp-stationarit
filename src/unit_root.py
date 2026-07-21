"""
Manual OLS-based ADF-style unit-root regressions following the paper.

The paper reports coefficient tables (intercept, lagged level, lagged diff),
t-statistics, R², and Durbin-Watson, which require explicit OLS construction
rather than statsmodels.tsa.stattools.adfuller (which hides internals).

Level regression (paper Step 5):
    ΔY_t = α₀ + γ·Y_{t-1} + α₁·ΔY_{t-1} + ε_t
    Decision statistic: t(γ)  — compare to DF critical value

Differenced-series stationarity regression (paper Step 8):
    ΔZ_t = α₀ + γ·Z_{t-1} + ε_t
    where Z = DLNY (no extra lag needed to reproduce paper targets)
"""

from typing import Dict

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.stattools import durbin_watson


def _align_regression(
    dep: pd.Series,
    regressors: pd.DataFrame,
) -> tuple:
    """Align dep and regressors, drop NaN rows."""
    df = pd.concat([dep, regressors], axis=1).dropna()
    y = df.iloc[:, 0].values
    X = df.iloc[:, 1:].values
    return y, X, df.index


def run_level_adf_regression(lny: pd.Series) -> Dict:
    """
    Run the paper's level unit-root regression on LNY (log GDP).

    Specification:
        ΔLNY_t = α₀ + γ·LNY_{t-1} + α₁·ΔLNY_{t-1} + ε_t

    Paper targets:
        α₀ ≈ 0.020348, γ ≈ -0.017680, α₁ ≈ 0.353951
        t(α₀) ≈ 2.407, t(γ) ≈ -1.817, t(α₁) ≈ 6.020
        R² ≈ 0.146846, DW ≈ 2.062047

    Parameters
    ----------
    lny : pd.Series
        Natural log of GDP (255 obs, quarterly PeriodIndex).

    Returns
    -------
    dict
        Regression results with coefficients, t-stats, p-values, R², DW.
    """
    dlny = lny.diff()           # ΔLNY_t
    lny_lag1 = lny.shift(1)    # LNY_{t-1}
    dlny_lag1 = dlny.shift(1)  # ΔLNY_{t-1}

    dep = dlny.rename("dLNY")
    regressors = pd.DataFrame({
        "const":    1.0,
        "LNY_l1":  lny_lag1,
        "dLNY_l1": dlny_lag1,
    }, index=lny.index)

    y, X, idx = _align_regression(dep, regressors)

    # Using statsmodels.api.OLS — Context7 confirmed
    model = sm.OLS(y, X)
    result = model.fit()

    dw = durbin_watson(result.resid)
    coef_names = ["intercept", "gamma", "alpha1"]

    return {
        "n_obs": int(len(y)),
        "sample_start": str(idx[0]),
        "sample_end": str(idx[-1]),
        "coefficients": dict(zip(coef_names, result.params.tolist())),
        "t_statistics": dict(zip(coef_names, result.tvalues.tolist())),
        "p_values":     dict(zip(coef_names, result.pvalues.tolist())),
        "r_squared": float(result.rsquared),
        "r_squared_adj": float(result.rsquared_adj),
        "durbin_watson": float(dw),
        "df_gamma_tstat": float(result.tvalues[1]),   # t(γ) for DF decision
        "aic": float(result.aic),
        "resid": result.resid,
        "ols_result": result,
    }


def run_diff_stationarity_regression(dlny: pd.Series) -> Dict:
    """
    Run the paper's first-difference stationarity regression on DLNY.

    Specification (no extra lag — best matches paper targets per OCR note):
        ΔDLNY_t = α₀ + γ·DLNY_{t-1} + ε_t

    Paper targets:
        α₀ ≈ 0.005049, γ ≈ -0.632433
        t(α₀) ≈ 6.783, t(γ) ≈ -10.796
        R² ≈ 0.317093, DW ≈ 2.068089
    DF critical value at 1% ≈ -3.456 → reject unit root → DLNY is stationary.

    Parameters
    ----------
    dlny : pd.Series
        First difference of log GDP (254 obs).

    Returns
    -------
    dict
        Regression results.
    """
    d_dlny    = dlny.diff()       # ΔDLNY_t
    dlny_lag1 = dlny.shift(1)    # DLNY_{t-1}

    dep = d_dlny.rename("d2LNY")
    regressors = pd.DataFrame({
        "const":    1.0,
        "DLNY_l1": dlny_lag1,
    }, index=dlny.index)

    y, X, idx = _align_regression(dep, regressors)

    model  = sm.OLS(y, X)
    result = model.fit()

    dw = durbin_watson(result.resid)
    coef_names = ["intercept", "gamma"]

    return {
        "n_obs": int(len(y)),
        "sample_start": str(idx[0]),
        "sample_end": str(idx[-1]),
        "coefficients": dict(zip(coef_names, result.params.tolist())),
        "t_statistics": dict(zip(coef_names, result.tvalues.tolist())),
        "p_values":     dict(zip(coef_names, result.pvalues.tolist())),
        "r_squared": float(result.rsquared),
        "r_squared_adj": float(result.rsquared_adj),
        "durbin_watson": float(dw),
        "df_gamma_tstat": float(result.tvalues[1]),
        "resid": result.resid,
        "ols_result": result,
    }


def df_critical_values() -> Dict[str, float]:
    """
    Return approximate Dickey-Fuller critical values for intercept model.

    Source: MacKinnon (1996) approximate critical values for T≈250.

    Returns
    -------
    dict
        Critical values at 1%, 5%, 10% significance levels.
    """
    # Custom — Context7 found no library equivalent for exact MacKinnon table
    return {
        "1pct": -3.456093,   # paper reports this for differenced series
        "5pct": -2.872536,
        "10pct": -2.572606,
    }


def interpret_df_test(t_stat: float, critical_values: Dict[str, float]) -> str:
    """
    Interpret DF test statistic against critical values.

    Parameters
    ----------
    t_stat : float
        The estimated t-statistic on the lagged level coefficient γ.
    critical_values : dict
        Dict with keys '1pct', '5pct', '10pct'.

    Returns
    -------
    str
        Interpretation string.
    """
    cv1  = critical_values["1pct"]
    cv5  = critical_values["5pct"]
    cv10 = critical_values["10pct"]

    if t_stat < cv1:
        return f"Reject H0 at 1% (t={t_stat:.4f} < CV1%={cv1:.4f}). Series is stationary."
    elif t_stat < cv5:
        return f"Reject H0 at 5% (t={t_stat:.4f} < CV5%={cv5:.4f}). Series is stationary."
    elif t_stat < cv10:
        return f"Reject H0 at 10% (t={t_stat:.4f} < CV10%={cv10:.4f}). Series is borderline."
    else:
        return (
            f"Fail to reject H0 (t={t_stat:.4f} > CV5%={cv5:.4f}). "
            "Series appears nonstationary (unit root not rejected)."
        )
