"""
Correlogram tables with ACF, PACF, and Ljung-Box Q-statistics.

Mirrors the style of EViews correlogram output used in the paper.

Uses statsmodels.tsa.stattools — Context7 confirmed.
"""

from typing import Optional

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import acf, pacf
from statsmodels.stats.diagnostic import acorr_ljungbox


def compute_correlogram(
    series: pd.Series,
    nlags: int = 30,
    adjusted: bool = False,
) -> pd.DataFrame:
    """
    Compute correlogram table with AC, PAC, Ljung-Box Q-stat, and p-values.

    Parameters
    ----------
    series : pd.Series
        Input time series.
    nlags : int
        Number of lags to compute. Default 30.
    adjusted : bool
        If True, use adjusted (T-k) denominator for AC (Box-Pierce style).
        EViews uses adjusted=False by default. Default False.

    Returns
    -------
    pd.DataFrame
        Columns: lag, ac, pac, q_stat, q_pvalue.
    """
    arr = series.dropna().values.astype(float)

    # Using statsmodels.tsa.stattools — Context7 confirmed
    ac_vals  = acf(arr,  nlags=nlags, fft=True, adjusted=adjusted, alpha=None)
    pac_vals = pacf(arr, nlags=nlags, alpha=None)

    # Ljung-Box test for all lags 1..nlags
    lb = acorr_ljungbox(arr, lags=nlags, return_df=True)

    # Build table: lags 1..nlags (skip lag-0 which is always 1.0)
    rows = []
    for k in range(1, nlags + 1):
        rows.append({
            "lag": k,
            "ac":  float(ac_vals[k]),
            "pac": float(pac_vals[k]),
            "q_stat":   float(lb.loc[k, "lb_stat"]),
            "q_pvalue": float(lb.loc[k, "lb_pvalue"]),
        })

    return pd.DataFrame(rows).set_index("lag")


def print_correlogram(table: pd.DataFrame, title: str = "Correlogram") -> None:
    """
    Print a formatted correlogram table to stdout.

    Parameters
    ----------
    table : pd.DataFrame
        Output of compute_correlogram.
    title : str
        Title to print above the table.
    """
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")
    print(f"{'Lag':>5}  {'AC':>8}  {'PAC':>8}  {'Q-Stat':>10}  {'Prob':>8}")
    print(f"{'-'*50}")
    for lag, row in table.iterrows():
        print(
            f"{lag:>5}  {row['ac']:>8.4f}  {row['pac']:>8.4f}  "
            f"{row['q_stat']:>10.4f}  {row['q_pvalue']:>8.4f}"
        )
    print()


def correlogram_summary(table: pd.DataFrame) -> dict:
    """
    Extract key statistics from correlogram for validation.

    Parameters
    ----------
    table : pd.DataFrame
        Output of compute_correlogram.

    Returns
    -------
    dict
        lag1_ac, lag1_pac, and whether AC decays slowly (lag1_ac > 0.8).
    """
    lag1_ac  = float(table.loc[1, "ac"])
    lag1_pac = float(table.loc[1, "pac"])
    slow_decay = lag1_ac > 0.8
    return {
        "lag1_ac": lag1_ac,
        "lag1_pac": lag1_pac,
        "slow_decay": slow_decay,
        "nonstationarity_signal": slow_decay,
    }
