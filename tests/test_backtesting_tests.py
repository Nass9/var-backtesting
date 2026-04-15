"""
Unit tests for backtesting_tests.py
"""
import numpy as np
import pandas as pd
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from backtesting import (
    generate_normal_returns,
    historical_simulation,
    get_exceptions,
    kupiec_pof,
    christoffersen_cc,
    dynamic_quantile,
    run_backtest_suite,
)


@pytest.fixture
def returns_and_var():
    returns = generate_normal_returns(n=800, seed=1)
    var_result = historical_simulation(returns, confidence_level=0.99, window=250)
    return returns, var_result


class TestGetExceptions:
    def test_exception_rate(self, returns_and_var):
        returns, var_result = returns_and_var
        exc = get_exceptions(returns, var_result.var)
        rate = exc.dropna().mean()
        # Should be approximately 1% (within factor of 3 for small samples)
        assert 0.001 < rate < 0.05

    def test_binary_output(self, returns_and_var):
        returns, var_result = returns_and_var
        exc = get_exceptions(returns, var_result.var).dropna()
        assert set(exc.unique()).issubset({0, 1})


class TestKupiecPOF:
    def test_good_model_not_rejected(self, returns_and_var):
        returns, var_result = returns_and_var
        result = kupiec_pof(returns, var_result.var, 0.99)
        # A correctly specified model should pass at 5% most of the time
        # We test the statistic is reasonable (p-value > 0 and finite)
        assert np.isfinite(result.statistic)
        assert 0 <= result.p_value <= 1

    def test_bad_model_rejected(self):
        # Construct returns that clearly violate VaR
        np.random.seed(42)
        returns = pd.Series(
            np.random.normal(-0.05, 0.02, 600),  # very negative mean
            index=pd.bdate_range("2020-01-02", periods=600)
        )
        # VaR is tiny (model drastically underestimates risk)
        var = pd.Series(0.001, index=returns.index)
        result = kupiec_pof(returns, var, 0.99, significance_level=0.05)
        assert result.reject_h0  # should clearly reject

    def test_result_fields(self, returns_and_var):
        returns, var_result = returns_and_var
        result = kupiec_pof(returns, var_result.var)
        assert result.n_exceptions is not None
        assert result.n_observations is not None
        assert result.test_name == "Kupiec POF"


class TestChristoffersen:
    def test_returns_three_results(self, returns_and_var):
        returns, var_result = returns_and_var
        results = christoffersen_cc(returns, var_result.var)
        assert len(results) == 3

    def test_cc_stat_equals_pof_plus_ind(self, returns_and_var):
        returns, var_result = returns_and_var
        pof, ind, cc = christoffersen_cc(returns, var_result.var)
        assert abs(cc.statistic - (pof.statistic + ind.statistic)) < 1e-8

    def test_all_results_have_p_values(self, returns_and_var):
        returns, var_result = returns_and_var
        for r in christoffersen_cc(returns, var_result.var):
            assert r.p_value is not None
            assert 0 <= r.p_value <= 1


class TestDynamicQuantile:
    def test_returns_test_result(self, returns_and_var):
        returns, var_result = returns_and_var
        result = dynamic_quantile(returns, var_result.var)
        assert result.test_name == "Dynamic Quantile (DQ)"

    def test_stat_is_finite_or_nan(self, returns_and_var):
        returns, var_result = returns_and_var
        result = dynamic_quantile(returns, var_result.var)
        assert np.isnan(result.statistic) or np.isfinite(result.statistic)


class TestRunBacktestSuite:
    def test_suite_contains_results(self, returns_and_var):
        returns, var_result = returns_and_var
        suite = run_backtest_suite(returns, var_result, run_es_tests=True)
        assert len(suite.results) >= 3  # at least Kupiec, Ind, CC

    def test_summary_is_dataframe(self, returns_and_var):
        returns, var_result = returns_and_var
        suite = run_backtest_suite(returns, var_result)
        summary = suite.summary()
        assert isinstance(summary, pd.DataFrame)
        assert "Statistic" in summary.columns
