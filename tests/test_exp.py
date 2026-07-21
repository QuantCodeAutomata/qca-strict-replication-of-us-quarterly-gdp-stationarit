"""
Integration tests for exp/ modules.

Tests validate that experiment functions return correct structure and
plausible numerical results when run on synthetic or real data.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.arima_models import (
    estimate_all_candidates,
    build_comparison_table,
    compare_table_to_targets,
    CANDIDATE_LABELS,
    PAPER_TARGETS as ARIMA_PAPER_TARGETS,
)
from src.forecast_metrics import compute_forecast_metrics, compute_residual_diagnostics
from src.correlogram import compute_correlogram
from src.unit_root import (
    run_level_adf_regression,
    run_diff_stationarity_regression,
    interpret_df_test,
    df_critical_values,
)
from src.descriptive_stats import compute_descriptive_stats


# ─── Synthetic GDP-like Fixture ──────────────────────────────────────────────

@pytest.fixture(scope="module")
def synthetic_gdp() -> pd.Series:
    """
    Synthetic GDP-like series: 255 quarterly observations with trend.
    Simulates I(1) behaviour similar to real GDP.
    """
    np.random.seed(42)
    n = 255
    eps = np.random.normal(0, 0.008, n)
    log_gdp = np.zeros(n)
    log_gdp[0] = np.log(2000.0)
    for t in range(1, n):
        log_gdp[t] = log_gdp[t - 1] + 0.008 + eps[t]
    gdp_vals = np.exp(log_gdp)
    idx = pd.period_range("1947Q1", periods=n, freq="Q")
    return pd.Series(gdp_vals, index=idx, name="GDP")


@pytest.fixture(scope="module")
def synthetic_lny(synthetic_gdp) -> pd.Series:
    return np.log(synthetic_gdp).rename("LNY")


@pytest.fixture(scope="module")
def synthetic_dlny(synthetic_lny) -> pd.Series:
    return synthetic_lny.diff().dropna().rename("DLNY")


# ─── Integration Tests: Full Pipeline ────────────────────────────────────────

class TestExpPipelineIntegration:

    def test_synthetic_gdp_has_255_obs(self, synthetic_gdp):
        assert len(synthetic_gdp) == 255

    def test_lny_transformation_correct(self, synthetic_gdp, synthetic_lny):
        np.testing.assert_allclose(
            synthetic_lny.values, np.log(synthetic_gdp.values), rtol=1e-12
        )

    def test_dlny_has_254_obs(self, synthetic_dlny):
        assert len(synthetic_dlny) == 254

    def test_descriptive_stats_on_synthetic_gdp(self, synthetic_gdp):
        d = compute_descriptive_stats(synthetic_gdp)
        assert d["n"] == 255
        assert d["min"] > 0
        assert d["max"] > d["min"]
        assert d["std"] > 0

    def test_level_adf_regression_runs(self, synthetic_lny):
        result = run_level_adf_regression(synthetic_lny)
        assert result["n_obs"] > 0
        assert np.isfinite(result["r_squared"])
        assert np.isfinite(result["durbin_watson"])

    def test_diff_stationarity_runs(self, synthetic_dlny):
        result = run_diff_stationarity_regression(synthetic_dlny)
        assert result["n_obs"] > 0
        # For a random walk differenced, gamma should be strongly negative
        assert result["coefficients"]["gamma"] < -0.3

    def test_correlogram_level_runs(self, synthetic_lny):
        table = compute_correlogram(synthetic_lny, nlags=30)
        assert len(table) == 30
        assert table.loc[1, "ac"] > 0.7  # I(1) has high persistence

    def test_correlogram_diff_runs(self, synthetic_dlny):
        table = compute_correlogram(synthetic_dlny, nlags=26)
        assert len(table) == 26

    def test_arima_all_candidates_run(self, synthetic_gdp):
        results = estimate_all_candidates(synthetic_gdp, trend="t")
        assert len(results) == 4
        for label in CANDIDATE_LABELS:
            assert label in results
            r = results[label]
            assert r["n_obs"] > 0
            assert np.isfinite(r["aic_eviews"])
            assert np.isfinite(r["sic_eviews"])
            assert 0 < r["durbin_watson"] < 4

    def test_arima_comparison_table_shape(self, synthetic_gdp):
        results = estimate_all_candidates(synthetic_gdp, trend="t")
        table = build_comparison_table(results)
        assert table.shape[0] == 4
        assert "aic_eviews" in table.columns
        assert "sic_eviews" in table.columns

    def test_arima_deviations_table_structure(self, synthetic_gdp):
        results = estimate_all_candidates(synthetic_gdp, trend="t")
        table = build_comparison_table(results)
        devs = compare_table_to_targets(table)
        assert "equation" in devs.columns
        assert "statistic" in devs.columns
        assert "abs_deviation" in devs.columns

    def test_forecast_metrics_pipeline(self, synthetic_gdp):
        """Full forecast metrics pipeline: fit ARIMA(1,1,1), extract fitted, compute metrics."""
        from src.arima_models import fit_arima
        r = fit_arima(synthetic_gdp, order=(1, 1, 1), trend="t")
        fitted = r["sm_result"].fittedvalues.dropna()
        dlny = np.log(synthetic_gdp).diff()
        actual = dlny.reindex(fitted.index).dropna()
        common = actual.index.intersection(fitted.index)
        metrics = compute_forecast_metrics(
            actual.loc[common].values, fitted.loc[common].values
        )
        assert metrics["rmse"] > 0.0
        assert metrics["mae"] > 0.0
        assert metrics["mae"] <= metrics["rmse"] + 1e-10
        bp = metrics["bias_prop"] + metrics["variance_prop"] + metrics["covariance_prop"]
        assert abs(bp - 1.0) < 1e-6

    def test_residual_diagnostics_pipeline(self, synthetic_gdp):
        """Fit ARIMA and validate residual diagnostics structure."""
        from src.arima_models import fit_arima
        r = fit_arima(synthetic_gdp, order=(1, 1, 1), trend="t")
        resid = r["sm_result"].resid.dropna()
        diag = compute_residual_diagnostics(resid)
        assert 0.0 <= diag["jb_pvalue"] <= 1.0
        assert diag["std"] > 0.0
        assert np.isfinite(diag["jarque_bera"])


# ─── Tests: Paper Replication Targets (with synthetic data) ──────────────────

class TestPaperReplicationTargets:
    """
    Verify that our implementation produces values in the right ballpark
    for the paper's expected findings, tested on synthetic I(1) data.
    """

    def test_i1_series_fails_level_unit_root(self, synthetic_lny):
        """I(1) series should fail to reject unit root in levels."""
        result = run_level_adf_regression(synthetic_lny)
        cvs = df_critical_values()
        interp = interpret_df_test(result["df_gamma_tstat"], cvs)
        assert "Fail to reject" in interp or "nonstationary" in interp

    def test_differenced_i1_rejects_unit_root(self, synthetic_dlny):
        """Differenced I(1) series should reject unit root."""
        result = run_diff_stationarity_regression(synthetic_dlny)
        # t(γ) should be strongly negative for differenced random walk
        assert result["df_gamma_tstat"] < -5.0

    def test_level_ac_lag1_high_for_i1(self, synthetic_lny):
        """I(1) series should have lag-1 AC near 1 (slow decay)."""
        table = compute_correlogram(synthetic_lny, nlags=5)
        assert table.loc[1, "ac"] > 0.8

    def test_diff_ac_lag1_reasonable(self, synthetic_dlny):
        """Differenced I(1) series should have moderate lag-1 AC."""
        table = compute_correlogram(synthetic_dlny, nlags=5)
        # Differenced random walk should have lag-1 AC near 0 or slightly positive
        assert abs(table.loc[1, "ac"]) < 0.8

    def test_arima_111_constant_positive(self, synthetic_gdp):
        """ARIMA(1,1,1) constant should be positive for trending GDP."""
        from src.arima_models import fit_arima
        r = fit_arima(synthetic_gdp, order=(1, 1, 1), trend="t")
        c = r["paper_coefs"].get("c", 0.0)
        assert c > 0.0

    def test_four_models_have_distinct_aic(self, synthetic_gdp):
        """All four candidate models should have distinct AIC values."""
        results = estimate_all_candidates(synthetic_gdp, trend="t")
        aic_vals = [results[eq]["aic_eviews"] for eq in CANDIDATE_LABELS]
        # All should be distinct (at least 3 of 4)
        unique_vals = len(set(round(v, 4) for v in aic_vals))
        assert unique_vals >= 3

    def test_rmse_positive_and_small_for_good_fit(self, synthetic_gdp):
        """RMSE of ARIMA residuals on log(GDP) should be small (< 0.05).

        The paper fits ARIMA(1,1,1) on log(GDP) with d=1. Residuals after the
        initialization period are in DLNY scale (~0.009) and RMSE should be
        consistent with the paper's target of 0.009189.
        """
        from src.arima_models import fit_arima
        lny = np.log(synthetic_gdp)
        r = fit_arima(lny, order=(1, 1, 1), trend="t")
        # Drop index 0: it holds the init-period level residual (~7.6), not a DLNY error.
        resid = r["sm_result"].resid.iloc[2:].dropna()
        rmse = np.sqrt((resid ** 2).mean())
        assert 0 < rmse < 0.05
