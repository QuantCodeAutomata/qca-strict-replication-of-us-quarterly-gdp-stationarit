"""
ARIMA model estimation and candidate-model comparison table.

Estimates the four candidate ARIMA models from the paper on DLNY_t (first
difference of log GDP). All models include a constant/drift term.

Paper candidate models (d=1, with constant):
    Eq1: ARIMA(1,1,0) — c=0.007984, ar1=0.367567
    Eq2: ARIMA(2,1,0) — c=0.008025, ar1=0.332860, ar2=0.088608
    Eq3: ARIMA(1,1,1) — c=0.007999, ar1=0.485481, ma1=-0.134935  [SELECTED]
    Eq4: ARIMA(2,1,1) — c=0.008012, ar1=-0.218832, ar2=0.302587, ma1=0.557360

Information criteria follow EViews convention: divided by T (log-likelihood/T).

Uses statsmodels.tsa.arima.model.ARIMA — Context7 confirmed.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.stats.stattools import durbin_watson


# Candidate model specifications: (p, d, q)
CANDIDATE_ORDERS: List[Tuple[int, int, int]] = [
    (1, 1, 0),  # Eq1
    (2, 1, 0),  # Eq2
    (1, 1, 1),  # Eq3 — paper's preferred
    (2, 1, 1),  # Eq4
]

CANDIDATE_LABELS = ["Eq1", "Eq2", "Eq3", "Eq4"]

# Paper AIC targets (EViews style: AIC = 2k/T - 2*logL/T  →  reported per-obs)
PAPER_TARGETS = {
    "Eq1": {"c": 0.007984, "ar1": 0.367567,
             "aic": -6.520910, "sci": -6.492978, "dw": 2.068089},
    "Eq2": {"c": 0.008025, "ar1": 0.332860, "ar2": 0.088608,
             "aic": -6.518205, "sci": -6.476188, "dw": 1.967281},
    "Eq3": {"c": 0.007999, "ar1": 0.485481, "ma1": -0.134935,
             "aic": -6.517860, "sci": -6.475960, "dw": 2.020407},
    "Eq4": {"c": 0.008012, "ar1": -0.218832, "ar2": 0.302587, "ma1": 0.557360,
             "aic": -6.520263, "sci": -6.464240, "dw": 1.981934},
}


def _eviews_aic(llf: float, nobs: int, k: int) -> float:
    """
    Compute EViews-style AIC (per-observation, not total).

    EViews: AIC = -2*logL/T + 2*k/T

    Parameters
    ----------
    llf : float
        Log-likelihood from ARIMA fit.
    nobs : int
        Number of observations used in estimation.
    k : int
        Number of estimated parameters (including variance).

    Returns
    -------
    float
        AIC in EViews per-observation format.
    """
    return (-2.0 * llf + 2.0 * k) / nobs


def _eviews_sic(llf: float, nobs: int, k: int) -> float:
    """
    Compute EViews-style SIC/BIC (Schwarz criterion, per-observation).

    EViews: SIC = -2*logL/T + k*ln(T)/T

    Parameters
    ----------
    llf : float
        Log-likelihood.
    nobs : int
        Number of observations.
    k : int
        Number of parameters.

    Returns
    -------
    float
        SIC in EViews per-observation format.
    """
    return (-2.0 * llf + k * np.log(nobs)) / nobs


def fit_arima(
    gdp: pd.Series,
    order: Tuple[int, int, int],
    trend: str = "t",
) -> Dict:
    """
    Fit an ARIMA model and return a result dictionary compatible with the paper's table.

    Parameters
    ----------
    gdp : pd.Series
        GDP level series (used as input; differencing is done internally by ARIMA).
    order : tuple
        (p, d, q) order of the ARIMA model.
    trend : str
        Trend specification. For d=1, use 't' (linear trend in levels = constant in
        differenced model, matching EViews 'c' behaviour). Default 't'.

    Returns
    -------
    dict
        Contains coefficients, AIC, SIC, DW, log-likelihood, fitted values, residuals.
    """
    p, d, q = order
    # statsmodels: for d=1, trend='t' adds a drift constant to the differenced model.
    # trend='c' is invalid for d>0 in statsmodels (eliminates with differencing).
    # Using statsmodels.tsa.arima.model.ARIMA — Context7 confirmed
    model = ARIMA(gdp, order=order, trend=trend)
    result = model.fit()

    # Extract coefficients in order: [intercept/drift, ar params, ma params]
    params = result.params
    param_names = result.param_names

    coef_dict: Dict[str, float] = {}
    for name, val in zip(param_names, params):
        coef_dict[name] = float(val)

    # Map to paper-style names.
    # When trend="t" with d=1, statsmodels names the drift parameter "x1"
    # (linear trend in levels → constant in differenced model).
    paper_coefs: Dict[str, float] = {}
    for name, val in coef_dict.items():
        low = name.lower()
        if "intercept" in low or "const" in low or low in ("drift", "x1"):
            paper_coefs["c"] = val
        elif "ar.l1" in low or "ar1" in low:
            paper_coefs["ar1"] = val
        elif "ar.l2" in low or "ar2" in low:
            paper_coefs["ar2"] = val
        elif "ma.l1" in low or "ma1" in low:
            paper_coefs["ma1"] = val
        elif "sigma" not in low:
            paper_coefs[name] = val

    # Number of free parameters (excluding variance sigma²)
    k_free = len([n for n in param_names if "sigma" not in n.lower()])
    k_total = len(params)  # includes sigma

    nobs = int(result.nobs)
    llf  = float(result.llf)

    # EViews-style per-observation information criteria
    aic_ev = _eviews_aic(llf, nobs, k_free)
    sic_ev = _eviews_sic(llf, nobs, k_free)

    # Durbin-Watson on DLNY-scale residuals.
    # For ARIMA(p,1,q) on lny, fittedvalues are on the lny (level) scale.
    # The DLNY-scale fitted values are: fitted[t] - lny[t-1].
    # Residuals on the differenced scale: dlny[t] - fitted_dlny[t].
    # This matches the EViews convention used in the paper.
    if d >= 1 and hasattr(gdp, "shift"):
        fitted_dlny = result.fittedvalues - gdp.shift(d)
        actual_dlny = gdp.diff(d)
        resid_dlny = (actual_dlny - fitted_dlny).dropna()
        dw = float(durbin_watson(resid_dlny.values))
    else:
        resid_dlny = result.resid.dropna()
        dw = float(durbin_watson(resid_dlny.values))

    resid = result.resid

    # T-statistics
    tstat_dict: Dict[str, float] = {}
    for name, t in zip(param_names, result.tvalues):
        low = name.lower()
        if "intercept" in low or "const" in low or low in ("drift", "x1"):
            tstat_dict["c"] = float(t)
        elif "ar.l1" in low:
            tstat_dict["ar1"] = float(t)
        elif "ar.l2" in low:
            tstat_dict["ar2"] = float(t)
        elif "ma.l1" in low:
            tstat_dict["ma1"] = float(t)

    # fitted_dlny and resid_dlny are on the differenced scale (paper's evaluation scale)
    if d >= 1 and hasattr(gdp, "shift"):
        _fitted_dlny = result.fittedvalues - gdp.shift(d)
        _resid_dlny = (gdp.diff(d) - _fitted_dlny).dropna()
    else:
        _fitted_dlny = result.fittedvalues
        _resid_dlny = resid.dropna()

    return {
        "order": order,
        "trend": trend,
        "n_obs": nobs,
        "llf": llf,
        "aic_eviews": float(aic_ev),
        "sic_eviews": float(sic_ev),
        "aic_statsmodels": float(result.aic),
        "bic_statsmodels": float(result.bic),
        "durbin_watson": float(dw),
        "paper_coefs": paper_coefs,
        "all_coefs": coef_dict,
        "t_stats": tstat_dict,
        "p_values": {
            name.lower(): float(p)
            for name, p in zip(param_names, result.pvalues)
        },
        "fitted_values": result.fittedvalues,
        "fitted_dlny": _fitted_dlny,   # DLNY-scale predictions
        "resid_dlny": _resid_dlny,     # DLNY-scale residuals (for RMSE, DW, diagnostics)
        "residuals": resid,
        "sm_result": result,
    }


def estimate_all_candidates(
    gdp: pd.Series,
    trend: str = "t",
) -> Dict[str, Dict]:
    """
    Estimate all four candidate ARIMA models.

    Parameters
    ----------
    gdp : pd.Series
        GDP level series (ARIMA will difference internally).
    trend : str
        Trend specification passed to all models.

    Returns
    -------
    dict
        Keys Eq1..Eq4, each containing the result dict from fit_arima.
    """
    results = {}
    for label, order in zip(CANDIDATE_LABELS, CANDIDATE_ORDERS):
        results[label] = fit_arima(gdp, order, trend=trend)
    return results


def build_comparison_table(results: Dict[str, Dict]) -> pd.DataFrame:
    """
    Build a comparison table of all candidate models similar to the paper's Table 2a.

    Parameters
    ----------
    results : dict
        Output of estimate_all_candidates.

    Returns
    -------
    pd.DataFrame
        Table indexed by equation label with all reported statistics.
    """
    rows = []
    for label in CANDIDATE_LABELS:
        r = results[label]
        row = {
            "label": label,
            "order": r["order"],
            "n_obs": r["n_obs"],
            "c": r["paper_coefs"].get("c", np.nan),
            "ar1": r["paper_coefs"].get("ar1", np.nan),
            "ar2": r["paper_coefs"].get("ar2", np.nan),
            "ma1": r["paper_coefs"].get("ma1", np.nan),
            "aic_eviews": r["aic_eviews"],
            "sic_eviews": r["sic_eviews"],
            "aic_statsmodels": r["aic_statsmodels"],
            "bic_statsmodels": r["bic_statsmodels"],
            "durbin_watson": r["durbin_watson"],
            "llf": r["llf"],
        }
        rows.append(row)
    return pd.DataFrame(rows).set_index("label")


def compare_table_to_targets(table: pd.DataFrame) -> pd.DataFrame:
    """
    Compare estimated table to paper's reported target values.

    Parameters
    ----------
    table : pd.DataFrame
        Output of build_comparison_table.

    Returns
    -------
    pd.DataFrame
        Deviations from paper targets for key columns.
    """
    rows = []
    for label, targets in PAPER_TARGETS.items():
        if label not in table.index:
            continue
        row_est = table.loc[label]
        for key, target_val in targets.items():
            if key == "sci":
                est_val = row_est.get("sic_eviews", np.nan)
            elif key == "aic":
                est_val = row_est.get("aic_eviews", np.nan)
            elif key == "dw":
                est_val = row_est.get("durbin_watson", np.nan)
            else:
                est_val = row_est.get(key, np.nan)
            abs_dev = abs(est_val - target_val) if not np.isnan(est_val) else np.nan
            rows.append({
                "equation": label,
                "statistic": key,
                "estimated": est_val,
                "paper_target": target_val,
                "abs_deviation": abs_dev,
            })
    return pd.DataFrame(rows)
