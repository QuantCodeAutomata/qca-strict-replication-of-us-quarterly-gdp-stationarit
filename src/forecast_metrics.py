"""
Forecast performance metrics following the paper.

Computes: RMSE, MAE, MAPE, Theil U coefficient, and Theil decomposition
(bias proportion, variance proportion, covariance proportion).

Paper targets for Eq3 ARIMA(1,1,1) on DLNY:
    RMSE = 0.009189, MAE = 0.006762, MAPE = 373.8144
    Bias Prop = 0.000000, Variance Prop = 0.456323, Covariance Prop = 0.543677

Custom — Context7 found no library equivalent for Theil decomposition (paper Eq.)
"""

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats


def compute_forecast_metrics(
    actual: np.ndarray,
    fitted: np.ndarray,
) -> Dict[str, float]:
    """
    Compute all forecast performance metrics reported in the paper.

    The Theil inequality coefficient U is computed as:
        U = sqrt(mean((actual - fitted)^2)) / (sqrt(mean(actual^2)) + sqrt(mean(fitted^2)))

    Theil decomposition (bias, variance, covariance proportions sum to 1):
        UM = (mean_actual - mean_fitted)^2 / MSE
        US = (std_actual - std_fitted)^2 / MSE
        UC = 2*(1-rho)*std_actual*std_fitted / MSE
    where rho is the correlation between actual and fitted.

    Parameters
    ----------
    actual : np.ndarray
        Actual (observed) values.
    fitted : np.ndarray
        Fitted/forecast values.

    Returns
    -------
    dict
        Keys: rmse, mae, mape, theil_u, bias_prop, variance_prop, covariance_prop.
    """
    # Remove NaN pairs
    mask = ~(np.isnan(actual) | np.isnan(fitted))
    a = actual[mask].astype(float)
    f = fitted[mask].astype(float)

    n = len(a)
    assert n > 0, "No valid (actual, fitted) pairs."

    errors = a - f

    # Basic metrics — Custom (paper-defined formulas)
    mse  = np.mean(errors ** 2)
    rmse = np.sqrt(mse)
    mae  = np.mean(np.abs(errors))

    # MAPE: mean(|error / actual| * 100)
    # Values near zero cause very large MAPE (paper reports 373.81)
    with np.errstate(divide="ignore", invalid="ignore"):
        pct_errors = np.abs(errors / a) * 100.0
        pct_errors = pct_errors[np.isfinite(pct_errors)]
    mape = float(np.mean(pct_errors)) if len(pct_errors) > 0 else np.nan

    # Theil U coefficient
    rms_a  = np.sqrt(np.mean(a ** 2))
    rms_f  = np.sqrt(np.mean(f ** 2))
    theil_u = rmse / (rms_a + rms_f) if (rms_a + rms_f) > 0 else np.nan

    # Theil decomposition
    mean_a = np.mean(a)
    mean_f = np.mean(f)
    std_a  = np.std(a, ddof=1)
    std_f  = np.std(f, ddof=1)
    rho    = float(np.corrcoef(a, f)[0, 1]) if std_a > 0 and std_f > 0 else 0.0

    bias_component = (mean_a - mean_f) ** 2
    var_component  = (std_a - std_f) ** 2
    cov_component  = 2.0 * (1.0 - rho) * std_a * std_f

    decomp_total = bias_component + var_component + cov_component
    if decomp_total > 1e-15:
        bias_prop = bias_component / decomp_total
        var_prop  = var_component  / decomp_total
        cov_prop  = cov_component  / decomp_total
    else:
        bias_prop = var_prop = cov_prop = np.nan

    return {
        "n_obs": int(n),
        "rmse": float(rmse),
        "mae":  float(mae),
        "mape": float(mape),
        "theil_u": float(theil_u) if not np.isnan(theil_u) else np.nan,
        "bias_prop":     float(bias_prop) if not np.isnan(bias_prop) else np.nan,
        "variance_prop": float(var_prop)  if not np.isnan(var_prop)  else np.nan,
        "covariance_prop": float(cov_prop) if not np.isnan(cov_prop) else np.nan,
    }


def compute_residual_diagnostics(residuals: pd.Series) -> Dict[str, float]:
    """
    Compute residual distribution diagnostics matching the paper's reported values.

    Paper targets for ARIMA(1,1,1) residuals:
        mean ≈ -1.57e-6, std ≈ 0.009207, skew ≈ 0.156706,
        kurt ≈ 4.671437, JB ≈ 30.48573, p ≈ 0.000000

    Parameters
    ----------
    residuals : pd.Series
        Model residuals.

    Returns
    -------
    dict
        mean, std, skewness, kurtosis (raw), jarque_bera, jb_pvalue.
    """
    arr = residuals.dropna().values.astype(float)
    T = len(arr)

    mean = float(np.mean(arr))
    std  = float(np.std(arr, ddof=1))

    # Using scipy.stats — Context7 confirmed
    skewness = float(stats.skew(arr, bias=False))
    kurt_raw = float(stats.kurtosis(arr, fisher=False, bias=False))  # raw kurtosis

    # Jarque-Bera: JB = T/6 * (S^2 + (K-3)^2/4)
    jb_stat = T / 6.0 * (skewness**2 + (kurt_raw - 3.0)**2 / 4.0)
    jb_pval = float(1.0 - stats.chi2.cdf(jb_stat, df=2))

    return {
        "n_obs": int(T),
        "mean": mean,
        "std":  std,
        "skewness": skewness,
        "kurtosis": kurt_raw,
        "jarque_bera": float(jb_stat),
        "jb_pvalue": float(jb_pval),
    }


def format_metrics_table(metrics: Dict[str, float]) -> pd.DataFrame:
    """
    Format forecast metrics as a single-row DataFrame for display.

    Parameters
    ----------
    metrics : dict
        Output of compute_forecast_metrics.

    Returns
    -------
    pd.DataFrame
        Formatted table.
    """
    paper_targets = {
        "rmse": 0.009189,
        "mae":  0.006762,
        "mape": 373.8144,
        "bias_prop":     0.000000,
        "variance_prop": 0.456323,
        "covariance_prop": 0.543677,
    }
    rows = []
    for key, val in metrics.items():
        if key == "n_obs":
            continue
        target = paper_targets.get(key, np.nan)
        rows.append({
            "metric": key,
            "computed": val,
            "paper_target": target,
            "abs_deviation": abs(val - target) if not np.isnan(target) else np.nan,
        })
    return pd.DataFrame(rows).set_index("metric")
