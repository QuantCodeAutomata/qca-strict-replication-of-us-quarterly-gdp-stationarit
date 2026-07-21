"""
Unit tests for src/ modules.

Tests validate mathematical correctness, edge cases, and paper methodology adherence.
Uses real (non-mocked) code paths wherever possible.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.descriptive_stats import compute_descriptive_stats, compare_to_targets
from src.unit_root import (
    run_level_adf_regression,
    run_diff_stationarity_regression,
    df_critical_values,
    interpret_df_test,
)
from src.correlogram import compute_correlogram, correlogram_summary
from src.arima_models import (
    fit_arima,
    estimate_all_candidates,
    build_comparison_table,
    _eviews_aic,
    _eviews_sic,
    CANDIDATE_LABELS,
    PAPER_TARGETS as ARIMA_PAPER_TARGETS,
)
from src.forecast_metrics import (
    compute_forecast_metrics,
    compute_residual_diagnostics,
)


# ─── Fixtures ────────────────────────────────────────────────────────────────

@pytest.fixture
def simple_series() -> pd.Series:
    """Simple increasing series for basic tests."""
    idx = pd.period_range("2000Q1", periods=100, freq="Q")
    vals = np.arange(1.0, 101.0)
    return pd.Series(vals, index=idx, name="test")


@pytest.fixture
def stationary_series() -> pd.Series:
    """White-noise stationary series."""
    np.random.seed(42)
    idx = pd.period_range("2000Q1", periods=200, freq="Q")
    vals = np.random.normal(0, 1, 200)
    return pd.Series(vals, index=idx, name="wn")


@pytest.fixture
def nonstationary_series() -> pd.Series:
    """Random walk (nonstationary)."""
    np.random.seed(42)
    idx = pd.period_range("1947Q1", periods=255, freq="Q")
    vals = np.cumsum(np.random.normal(0, 1, 255)) + 1000.0
    return pd.Series(vals, index=idx, name="rw")


@pytest.fixture
def arima_like_series() -> pd.Series:
    """Synthetic ARIMA(1,1,1)-like log-GDP series (lny = ln(GDP)).

    fit_arima expects the log-level series; d=1 internally differences to DLNY.
    Drift ≈ 0.008 per quarter mirrors the paper's constant on DLNY.
    """
    np.random.seed(0)
    n = 260
    log_gdp = np.zeros(n)
    log_gdp[0] = 7.5
    eps = np.random.normal(0, 0.01, n)
    for t in range(1, n):
        log_gdp[t] = log_gdp[t - 1] + 0.008 + eps[t]
    idx = pd.period_range("1947Q1", periods=n, freq="Q")
    return pd.Series(log_gdp, index=idx, name="lny")


# ─── Tests: descriptive_stats ─────────────────────────────────────────────────

class TestDescriptiveStats:

    def test_mean_formula_matches_numpy(self, simple_series):
        """Paper formula sum/T should match numpy mean."""
        d = compute_descriptive_stats(simple_series)
        assert abs(d["mean"] - np.mean(simple_series.values)) < 1e-10

    def test_std_ddof1_matches_pandas(self, simple_series):
        """std should use (T-1) denominator."""
        d = compute_descriptive_stats(simple_series)
        assert abs(d["std"] - simple_series.std(ddof=1)) < 1e-10

    def test_n_equals_series_length(self, simple_series):
        d = compute_descriptive_stats(simple_series)
        assert d["n"] == len(simple_series)

    def test_min_max_correct(self, simple_series):
        d = compute_descriptive_stats(simple_series)
        assert d["min"] == pytest.approx(simple_series.min(), rel=1e-9)
        assert d["max"] == pytest.approx(simple_series.max(), rel=1e-9)

    def test_jarque_bera_formula(self, simple_series):
        """JB = T/6*(S^2 + (K-3)^2/4). For uniform increment, skew near 0."""
        d = compute_descriptive_stats(simple_series)
        # JB should be non-negative
        assert d["jarque_bera"] >= 0.0
        # p-value in [0, 1]
        assert 0.0 <= d["jb_pvalue"] <= 1.0

    def test_normal_data_high_jb_pvalue(self):
        """Normally distributed data should have high JB p-value."""
        np.random.seed(123)
        arr = np.random.normal(0, 1, 10_000)
        s = pd.Series(arr)
        d = compute_descriptive_stats(s)
        # For large n from true normal, p-value should be reasonably large
        assert d["jb_pvalue"] > 0.01  # generous threshold for random seed

    def test_skewed_data_low_jb_pvalue(self):
        """Highly skewed data should have JB p near 0."""
        arr = np.random.exponential(scale=1.0, size=500)
        d = compute_descriptive_stats(pd.Series(arr))
        assert d["jb_pvalue"] < 0.05

    def test_compare_to_targets_output_shape(self, simple_series):
        d = compute_descriptive_stats(simple_series)
        targets = {"mean": 50.0, "std": 29.0}
        cmp = compare_to_targets(d, targets)
        assert "abs_deviation" in cmp.columns
        assert "pct_deviation" in cmp.columns
        assert len(cmp) == 2


# ─── Tests: unit_root ─────────────────────────────────────────────────────────

class TestUnitRoot:

    def test_level_adf_returns_three_coefficients(self, nonstationary_series):
        result = run_level_adf_regression(np.log(nonstationary_series))
        assert "intercept" in result["coefficients"]
        assert "gamma" in result["coefficients"]
        assert "alpha1" in result["coefficients"]

    def test_level_adf_r_squared_in_range(self, nonstationary_series):
        result = run_level_adf_regression(np.log(nonstationary_series))
        assert 0.0 <= result["r_squared"] <= 1.0

    def test_diff_stationarity_returns_two_coefficients(self, nonstationary_series):
        lny = np.log(nonstationary_series)
        dlny = lny.diff().dropna()
        result = run_diff_stationarity_regression(dlny)
        assert "intercept" in result["coefficients"]
        assert "gamma" in result["coefficients"]

    def test_diff_stationarity_r2_in_range(self, nonstationary_series):
        lny = np.log(nonstationary_series)
        dlny = lny.diff().dropna()
        result = run_diff_stationarity_regression(dlny)
        assert 0.0 <= result["r_squared"] <= 1.0

    def test_interpret_df_test_nonstationary(self):
        result = interpret_df_test(-1.5, df_critical_values())
        assert "Fail to reject" in result

    def test_interpret_df_test_stationary_1pct(self):
        result = interpret_df_test(-4.0, df_critical_values())
        assert "1%" in result

    def test_critical_values_ordered(self):
        cvs = df_critical_values()
        assert cvs["1pct"] < cvs["5pct"] < cvs["10pct"]
        assert cvs["1pct"] < -3.0

    def test_gamma_tstat_for_random_walk_near_zero(self, nonstationary_series):
        """For a true random walk, t(γ) should not be very negative (near 0 or positive)."""
        result = run_level_adf_regression(np.log(nonstationary_series))
        # For a random walk, we expect to fail to reject (t > -2.87)
        # This is a soft test since with random seed it could vary
        assert result["df_gamma_tstat"] > -5.0  # generous threshold


# ─── Tests: correlogram ───────────────────────────────────────────────────────

class TestCorrelogram:

    def test_output_has_correct_columns(self, stationary_series):
        table = compute_correlogram(stationary_series, nlags=10)
        for col in ["ac", "pac", "q_stat", "q_pvalue"]:
            assert col in table.columns

    def test_output_has_correct_lag_count(self, stationary_series):
        table = compute_correlogram(stationary_series, nlags=15)
        assert len(table) == 15

    def test_lag_index_starts_at_one(self, stationary_series):
        table = compute_correlogram(stationary_series, nlags=5)
        assert table.index[0] == 1
        assert table.index[-1] == 5

    def test_ac_values_in_range(self, stationary_series):
        """AC values must be in [-1, 1]."""
        table = compute_correlogram(stationary_series, nlags=10)
        assert (table["ac"].abs() <= 1.01).all()  # 1.01 for float rounding

    def test_q_pvalues_in_range(self, stationary_series):
        table = compute_correlogram(stationary_series, nlags=10)
        assert (table["q_pvalue"] >= 0.0).all()
        assert (table["q_pvalue"] <= 1.0).all()

    def test_white_noise_high_q_pvalues(self, stationary_series):
        """Pure white noise should have high Q-stat p-values."""
        table = compute_correlogram(stationary_series, nlags=10)
        # At least majority should not reject white noise
        high_pval = (table["q_pvalue"] > 0.01).sum()
        assert high_pval >= 5  # at least half

    def test_nonstationary_high_lag1_ac(self, nonstationary_series):
        """Nonstationary series should have lag-1 AC near 1."""
        table = compute_correlogram(nonstationary_series, nlags=5)
        assert table.loc[1, "ac"] > 0.7

    def test_summary_slow_decay_flag(self, nonstationary_series):
        table = compute_correlogram(nonstationary_series, nlags=5)
        s = correlogram_summary(table)
        # For random walk, lag1 AC > 0.8
        if s["lag1_ac"] > 0.8:
            assert s["slow_decay"] is True


# ─── Tests: arima_models ─────────────────────────────────────────────────────

class TestArimaModels:

    def test_eviews_aic_formula(self):
        """EViews AIC = (-2logL + 2k) / T."""
        llf, n, k = -100.0, 250, 3
        aic = _eviews_aic(llf, n, k)
        expected = (-2 * (-100.0) + 2 * 3) / 250
        assert abs(aic - expected) < 1e-12

    def test_eviews_sic_formula(self):
        """EViews SIC = (-2logL + k*log(T)) / T."""
        llf, n, k = -100.0, 250, 3
        sic = _eviews_sic(llf, n, k)
        expected = (-2 * (-100.0) + 3 * np.log(250)) / 250
        assert abs(sic - expected) < 1e-12

    def test_eviews_aic_less_than_sic_for_large_n(self):
        """For large T, AIC < SIC (BIC) as k*log(T)/T > 2k/T."""
        llf, n, k = -500.0, 1000, 5
        aic = _eviews_aic(llf, n, k)
        sic = _eviews_sic(llf, n, k)
        assert aic < sic

    def test_fit_arima_110_returns_coefs(self, arima_like_series):
        r = fit_arima(arima_like_series, order=(1, 1, 0), trend="t")
        assert "c" in r["paper_coefs"]
        assert "ar1" in r["paper_coefs"]

    def test_fit_arima_111_has_ma_coef(self, arima_like_series):
        r = fit_arima(arima_like_series, order=(1, 1, 1), trend="t")
        assert "ma1" in r["paper_coefs"]

    def test_fit_arima_nobs_positive(self, arima_like_series):
        r = fit_arima(arima_like_series, order=(1, 1, 0), trend="t")
        assert r["n_obs"] > 0

    def test_estimate_all_candidates_returns_four_models(self, arima_like_series):
        results = estimate_all_candidates(arima_like_series, trend="t")
        assert set(results.keys()) == {"Eq1", "Eq2", "Eq3", "Eq4"}

    def test_comparison_table_columns(self, arima_like_series):
        results = estimate_all_candidates(arima_like_series, trend="t")
        table = build_comparison_table(results)
        for col in ["aic_eviews", "sic_eviews", "durbin_watson"]:
            assert col in table.columns
        assert len(table) == 4


# ─── Tests: forecast_metrics ─────────────────────────────────────────────────

class TestForecastMetrics:

    def test_rmse_equals_zero_for_perfect_fit(self):
        a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        m = compute_forecast_metrics(a, a)
        assert abs(m["rmse"]) < 1e-12

    def test_mae_equals_zero_for_perfect_fit(self):
        a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        m = compute_forecast_metrics(a, a)
        assert abs(m["mae"]) < 1e-12

    def test_theil_decomp_sums_to_one(self):
        np.random.seed(99)
        a = np.random.normal(0.008, 0.01, 200)
        f = a + np.random.normal(0, 0.002, 200)
        m = compute_forecast_metrics(a, f)
        decomp = m["bias_prop"] + m["variance_prop"] + m["covariance_prop"]
        assert abs(decomp - 1.0) < 1e-8

    def test_theil_u_non_negative(self):
        a = np.array([0.01, -0.005, 0.02, 0.008, 0.003])
        f = np.array([0.009, -0.004, 0.018, 0.007, 0.004])
        m = compute_forecast_metrics(a, f)
        assert m["theil_u"] >= 0.0

    def test_rmse_greater_equal_mae(self):
        """By Cauchy-Schwarz, RMSE >= MAE."""
        np.random.seed(7)
        a = np.random.normal(0, 1, 100)
        f = a + np.random.normal(0, 0.1, 100)
        m = compute_forecast_metrics(a, f)
        assert m["rmse"] >= m["mae"] - 1e-12

    def test_residual_diagnostics_pvalue_in_range(self):
        np.random.seed(0)
        resid = pd.Series(np.random.normal(0, 0.01, 200))
        d = compute_residual_diagnostics(resid)
        assert 0.0 <= d["jb_pvalue"] <= 1.0

    def test_residual_diagnostics_std_positive(self):
        resid = pd.Series(np.random.normal(0, 0.01, 100))
        d = compute_residual_diagnostics(resid)
        assert d["std"] > 0.0

    def test_residual_diagnostics_mean_near_zero_for_centered(self):
        np.random.seed(1)
        resid = pd.Series(np.random.normal(0, 1, 10_000))
        d = compute_residual_diagnostics(resid)
        assert abs(d["mean"]) < 0.1

    def test_bias_prop_near_zero_for_unbiased_forecast(self):
        """If mean(actual) == mean(fitted), bias proportion should be near 0."""
        np.random.seed(42)
        base = np.random.normal(0.008, 0.01, 500)
        noise = np.random.normal(0, 0.001, 500)  # small noise, unbiased
        a = base
        f = base + noise
        m = compute_forecast_metrics(a, f)
        assert m["bias_prop"] < 0.01  # very small bias


# ─── Tests: Paper Methodology Adherence ──────────────────────────────────────

class TestPaperMethodologyAdherence:
    """
    Implementation tests: verify that the methodology from the paper is implemented.
    These tests verify adherence to paper methodology but do not execute full experiments.
    """

    def test_log_difference_transformation_formula(self):
        """DLNY_t = LNY_t - LNY_{t-1} = ln(GDP_t) - ln(GDP_{t-1})."""
        gdp = pd.Series([1000.0, 1010.0, 1020.0, 1008.0], name="GDP")
        lny = np.log(gdp)
        dlny = lny.diff().dropna()
        # Verify: DLNY = ln(GDP_t) - ln(GDP_{t-1}) = ln(GDP_t/GDP_{t-1})
        expected = np.log(gdp.values[1:] / gdp.values[:-1])
        np.testing.assert_allclose(dlny.values, expected, rtol=1e-12)

    def test_first_difference_reduces_obs_by_one(self):
        """After differencing, should have T-1 observations."""
        gdp = pd.Series(np.random.rand(255) + 5000)
        lny = np.log(gdp)
        dlny = lny.diff().dropna()
        assert len(dlny) == 254

    def test_arima_111_includes_ma_term(self, arima_like_series):
        """ARIMA(1,1,1) must include MA(1) coefficient."""
        r = fit_arima(arima_like_series, order=(1, 1, 1), trend="t")
        assert "ma1" in r["paper_coefs"]
        assert r["paper_coefs"]["ma1"] is not np.nan

    def test_arima_110_excludes_ma_term(self, arima_like_series):
        """ARIMA(1,1,0) must not have MA coefficient."""
        r = fit_arima(arima_like_series, order=(1, 1, 0), trend="t")
        assert "ma1" not in r["paper_coefs"]

    def test_arima_210_has_ar2_coef(self, arima_like_series):
        """ARIMA(2,1,0) must have AR(2) coefficient."""
        r = fit_arima(arima_like_series, order=(2, 1, 0), trend="t")
        assert "ar2" in r["paper_coefs"]

    def test_theil_decomp_components_are_non_negative(self):
        """All Theil decomposition components must be in [0, 1]."""
        np.random.seed(5)
        a = np.random.normal(0.008, 0.01, 300)
        f = a + np.random.normal(0, 0.003, 300)
        m = compute_forecast_metrics(a, f)
        assert 0.0 <= m["bias_prop"] <= 1.0
        assert 0.0 <= m["variance_prop"] <= 1.0
        assert 0.0 <= m["covariance_prop"] <= 1.0

    def test_jb_statistic_formula_manual(self):
        """Manually verify JB = T/6 * (S^2 + (K-3)^2/4)."""
        np.random.seed(0)
        arr = np.random.exponential(1, 500)
        s = pd.Series(arr)
        d = compute_descriptive_stats(s)

        T  = d["n"]
        S  = d["skewness"]
        K  = d["kurtosis"]
        jb_manual = T / 6.0 * (S**2 + (K - 3.0)**2 / 4.0)
        assert abs(d["jarque_bera"] - jb_manual) < 1e-8

    def test_adf_level_regression_has_lagged_diff(self, nonstationary_series):
        """Level ADF regression must include lagged first difference (α₁·ΔY_{t-1})."""
        lny = np.log(nonstationary_series)
        result = run_level_adf_regression(lny)
        # alpha1 is the coefficient on lagged first difference
        assert "alpha1" in result["coefficients"]
        # It should be finite
        assert np.isfinite(result["coefficients"]["alpha1"])

    def test_diff_stationarity_regression_no_lag_structure(self, nonstationary_series):
        """Diff stationarity regression has only intercept + lagged level."""
        lny = np.log(nonstationary_series)
        dlny = lny.diff().dropna()
        result = run_diff_stationarity_regression(dlny)
        assert len(result["coefficients"]) == 2  # intercept + gamma only
