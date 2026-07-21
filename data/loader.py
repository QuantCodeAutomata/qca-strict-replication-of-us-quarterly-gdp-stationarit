"""
GDP data acquisition from FRED via pandas-datareader.

Downloads candidate US quarterly GDP series for 1947Q1-2010Q3 and selects
the one that best matches the paper's reported descriptive statistics.

Paper targets:
    N=255, mean=6372.390, median=5776.600, min=1768.000,
    max=13363.50, std=3567.163, skew=0.583951, kurt=2.042012
"""

import os
import json
import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import pandas_datareader.data as web
from scipy import stats

logger = logging.getLogger(__name__)

# Paper's reported descriptive statistics for the GDP level series
PAPER_TARGETS: Dict[str, float] = {
    "n": 255,
    "mean": 6372.390,
    "median": 5776.600,
    "min": 1768.000,
    "max": 13363.50,
    "std": 3567.163,
    "skew": 0.583951,
    "kurt": 2.042012,
}

# FRED series candidates: (ticker, description)
FRED_CANDIDATES = [
    ("GDPC1",  "Real GDP, SA, SAAR, Chained 2012 dollars (current base)"),
    ("GDPC96", "Real GDP, SA, SAAR, Chained 1996 dollars (legacy)"),
    ("GDP",    "Nominal GDP, SA, SAAR, Billions of dollars"),
]

# Registry for exp_2 candidate universe (ticker -> label)
CANDIDATE_SERIES_REGISTRY: Dict[str, str] = {
    "GDPC1":  "Real GDP, Chained 2012 dollars, SAAR",
    "GDPC96": "Real GDP, Chained 1996 dollars, SAAR",
    "GDP":    "Nominal GDP, Billions of dollars, SAAR",
}

START_DATE = "1947-01-01"
END_DATE   = "2010-10-01"  # 2010Q3 ends Sep 30; fetch through Oct to be safe


def fetch_fred_series(
    ticker: str,
    start: str = START_DATE,
    end: str = END_DATE,
) -> pd.Series:
    """
    Fetch a FRED quarterly series using pandas-datareader.

    Parameters
    ----------
    ticker : str
        FRED series code.
    start : str
        Start date (YYYY-MM-DD). Default 1947-01-01.
    end : str
        End date (YYYY-MM-DD). Default 2010-10-01.

    Returns
    -------
    pd.Series
        Quarterly time series with PeriodIndex (quarterly).
        Returns None if fetch fails.
    """
    try:
        raw = web.DataReader(ticker, "fred", start, end)
        if raw is None or raw.empty:
            return None
        series = raw.iloc[:, 0].dropna()
        # Convert to quarterly PeriodIndex
        series.index = pd.PeriodIndex(series.index, freq="Q")
        # Restrict to 1947Q1-2010Q3
        series = series["1947Q1":"2010Q3"]
        return series
    except Exception as exc:
        logger.warning("Failed to fetch %s: %s", ticker, exc)
        return None


def compute_match_score(series: pd.Series) -> float:
    """
    Compute a normalized distance score between the series and the paper's targets.

    Lower score = better match. Observation count mismatch is heavily penalised.

    Parameters
    ----------
    series : pd.Series
        Candidate GDP level series.

    Returns
    -------
    float
        Weighted sum of absolute relative deviations.
    """
    if len(series) != int(PAPER_TARGETS["n"]):
        return 1e9  # disqualifying penalty

    score = 0.0
    score += abs(series.mean()   - PAPER_TARGETS["mean"])   / PAPER_TARGETS["mean"]
    score += abs(series.median() - PAPER_TARGETS["median"]) / PAPER_TARGETS["median"]
    score += abs(series.min()    - PAPER_TARGETS["min"])    / PAPER_TARGETS["min"]
    score += abs(series.max()    - PAPER_TARGETS["max"])    / PAPER_TARGETS["max"]
    score += abs(series.std(ddof=1) - PAPER_TARGETS["std"]) / PAPER_TARGETS["std"]
    return score


def select_best_candidate() -> Tuple[pd.Series, str, Dict]:
    """
    Iterate over FRED candidates and return the one with the lowest match score.

    Returns
    -------
    series : pd.Series
        Best-matching GDP level series.
    ticker : str
        FRED ticker of the selected series.
    registry : dict
        Full registry with scores for all candidates.
    """
    registry: Dict[str, dict] = {}
    best_score = np.inf
    best_series: Optional[pd.Series] = None
    best_ticker = ""

    for ticker, description in FRED_CANDIDATES:
        series = fetch_fred_series(ticker)
        if series is None or len(series) == 0:
            registry[ticker] = {"description": description, "n": 0, "score": 1e9,
                                "status": "fetch_failed"}
            continue

        score = compute_match_score(series)
        registry[ticker] = {
            "description": description,
            "n": len(series),
            "mean": float(series.mean()),
            "median": float(series.median()),
            "min": float(series.min()),
            "max": float(series.max()),
            "std": float(series.std(ddof=1)),
            "score": float(score),
            "status": "ok" if score < 1e9 else "n_mismatch",
        }
        if score < best_score:
            best_score = score
            best_series = series.copy()
            best_ticker = ticker

    if best_series is None:
        raise RuntimeError("No candidate series could be fetched from FRED.")

    logger.info("Selected series: %s (score=%.6f)", best_ticker, best_score)
    return best_series, best_ticker, registry


def load_gdp_data(cache_path: Optional[str] = None) -> Tuple[pd.Series, pd.Series, pd.Series, str, Dict]:
    """
    Load and transform the quarterly US GDP series used in the paper.

    Applies the paper's transformation sequence:
        LNY_t  = ln(GDP_t)
        DLNY_t = LNY_t - LNY_{t-1}

    Parameters
    ----------
    cache_path : str, optional
        Path to a CSV cache file. If provided and exists, loads from cache.

    Returns
    -------
    gdp : pd.Series
        GDP level series, 255 observations (1947Q1-2010Q3).
    lny : pd.Series
        Natural log of GDP.
    dlny : pd.Series
        First difference of log GDP (254 observations).
    ticker : str
        FRED ticker used.
    registry : dict
        Full candidate-series registry.
    """
    cache_file = Path(cache_path) if cache_path else Path(__file__).parent / "gdp_cache.csv"

    if cache_file.exists():
        df = pd.read_csv(cache_file, index_col=0)
        df.index = pd.PeriodIndex(df.index, freq="Q")
        gdp = df["GDP"]
        ticker = str(df.attrs.get("ticker", "CACHED"))
        registry = {}
    else:
        gdp, ticker, registry = select_best_candidate()
        df = gdp.rename("GDP").to_frame()
        df.to_csv(cache_file)
        # persist registry alongside
        reg_file = cache_file.parent / "candidate_registry.json"
        with open(reg_file, "w") as f:
            json.dump(registry, f, indent=2)

    assert len(gdp) == 255, (
        f"Expected 255 observations, got {len(gdp)}. "
        "Check FRED series or date range."
    )

    lny  = np.log(gdp).rename("LNY")
    dlny = lny.diff().dropna().rename("DLNY")

    assert len(dlny) == 254, f"Expected 254 differenced observations, got {len(dlny)}."

    return gdp, lny, dlny, ticker, registry


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    gdp, lny, dlny, ticker, registry = load_gdp_data()
    print(f"Loaded {ticker}: {len(gdp)} observations")
    print(f"Mean={gdp.mean():.3f}, Min={gdp.min():.3f}, Max={gdp.max():.3f}")
    print("Registry:", json.dumps(registry, indent=2))
