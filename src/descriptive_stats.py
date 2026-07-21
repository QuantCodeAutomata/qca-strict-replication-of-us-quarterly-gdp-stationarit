"""
Descriptive statistics following the paper's formulas.

Paper formulas:
    mean: y_bar = sum(y_i) / T
    variance: s^2 = sum((y_i - y_bar)^2) / (T - 1)
    Jarque-Bera: JB = T/6 * (S^2 + (K-3)^2/4)
"""

from typing import Dict

import numpy as np
import pandas as pd
from scipy import stats


def compute_descriptive_stats(series: pd.Series) -> Dict[str, float]:
    """
    Compute descriptive statistics following the paper's notation.

    Parameters
    ----------
    series : pd.Series
        Input time series.

    Returns
    -------
    dict
        Dictionary with keys: n, mean, median, min, max, std, skewness,
        kurtosis, jarque_bera, jb_pvalue.
    """
    arr = series.dropna().values.astype(float)
    T = len(arr)

    # Paper formulas — Custom (no library equivalent for exact paper form)
    y_bar = arr.sum() / T                          # Eq: y_bar = sum(y_i)/T
    s2 = np.sum((arr - y_bar) ** 2) / (T - 1)     # Eq: s^2 = sum((y_i-y_bar)^2)/(T-1)
    s = np.sqrt(s2)

    # scipy.stats for higher moments (consistent with EViews conventions)
    # Using scipy.stats — Context7 confirmed
    skewness = float(stats.skew(arr, bias=False))
    # EViews reports excess kurtosis + 3 (i.e., raw moment), not excess
    # scipy.stats.kurtosis with fisher=False gives raw kurtosis
    kurt_raw = float(stats.kurtosis(arr, fisher=False, bias=False))

    # Jarque-Bera: JB = T/6 * (S^2 + (K-3)^2/4)  — paper formula
    jb_stat = T / 6.0 * (skewness**2 + (kurt_raw - 3.0) ** 2 / 4.0)
    jb_pval = float(1.0 - stats.chi2.cdf(jb_stat, df=2))

    return {
        "n": int(T),
        "mean": float(y_bar),
        "median": float(np.median(arr)),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "std": float(s),
        "skewness": float(skewness),
        "kurtosis": float(kurt_raw),
        "jarque_bera": float(jb_stat),
        "jb_pvalue": float(jb_pval),
    }


def descriptive_stats_table(series: pd.Series, label: str = "Series") -> pd.DataFrame:
    """
    Return descriptive statistics as a formatted DataFrame.

    Parameters
    ----------
    series : pd.Series
        Input series.
    label : str
        Label for the series column.

    Returns
    -------
    pd.DataFrame
        One-row DataFrame with all statistics.
    """
    d = compute_descriptive_stats(series)
    return pd.DataFrame(d, index=[label])


def compare_to_targets(
    stats_dict: Dict[str, float],
    targets: Dict[str, float],
) -> pd.DataFrame:
    """
    Compare computed statistics against paper's targets.

    Parameters
    ----------
    stats_dict : dict
        Computed statistics from compute_descriptive_stats.
    targets : dict
        Paper's target values.

    Returns
    -------
    pd.DataFrame
        Table with computed, target, absolute deviation, and % deviation.
    """
    rows = []
    for key in targets:
        if key not in stats_dict:
            continue
        computed = stats_dict[key]
        target   = targets[key]
        abs_dev  = abs(computed - target)
        rel_dev  = abs_dev / abs(target) * 100 if target != 0 else np.nan
        rows.append({
            "statistic": key,
            "computed": computed,
            "target": target,
            "abs_deviation": abs_dev,
            "pct_deviation": rel_dev,
        })
    return pd.DataFrame(rows).set_index("statistic")
