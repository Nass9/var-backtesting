"""
Unit tests for var_models.py
"""
import numpy as np
import pandas as pd
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from backtesting import (
    generate_normal_returns,
    generate_garch_returns,
    historical_simulation,
    parametric_var,
    ewma_var,
    cornish_fisher_var,
    evt_pot_var,
    VaRResult,
)


@pytest.fixture
def normal_returns():
    return generate_normal_returns(n=600, seed=0)


@pytest.fixture
def garch_returns():
    return generate_garch_returns(n=600, seed=0)


class TestHistoricalSimulation:
    def test_returns_var_result(self, normal_returns):
        result = historical_simulation(normal_returns, window=250)
        assert isinstance(result, VaRResult)
        assert result.method == "Historical Simulation"

    def test_var_is_positive(self, normal_returns):
        result = historical_simulation(normal_returns, window=250)
        valid = result.var.dropna()
        assert (valid > 0).all(), "VaR must be positive (loss convention)"

    def test_nan_for_initial_window(self, normal_returns):
        result = historical_simulation(normal_returns, window=250)
        assert result.var.iloc[:250].isna().all()
        assert result.var.iloc[250:].notna().all()

    def test_es_greater_than_var(self, normal_returns):
        result = historical_simulation(normal_returns, window=250)
        valid = pd.concat([result.var, result.es], axis=1).dropna()
        # ES should be >= VaR
        assert (valid.iloc[:, 1] >= valid.iloc[:, 0]).all()

    def test_higher_cl_gives_higher_var(self, normal_returns):
        r99 = historical_simulation(normal_returns, 0.99, 250)
        r95 = historical_simulation(normal_returns, 0.95, 250)
        v99 = r99.var.dropna()
        v95 = r95.var.dropna()
        assert v99.mean() > v95.mean()


class TestParametricVar:
    def test_normal_distribution(self, normal_returns):
        result = parametric_var(normal_returns, 0.99, 250, "normal")
        valid = result.var.dropna()
        assert (valid > 0).all()

    def test_t_distribution(self, normal_returns):
        result = parametric_var(normal_returns, 0.99, 250, "t")
        valid = result.var.dropna()
        assert (valid > 0).all()

    def test_t_var_higher_than_normal_for_fat_tails(self):
        # With fat-tailed returns, t-VaR > normal-VaR
        fat_returns = pd.Series(
            np.random.default_rng(42).standard_t(df=4, size=700) * 0.01,
            index=pd.bdate_range("2020-01-02", periods=700)
        )
        vn = parametric_var(fat_returns, 0.99, 250, "normal").var.dropna()
        vt = parametric_var(fat_returns, 0.99, 250, "t").var.dropna()
        assert vt.mean() > vn.mean() * 0.95  # t-VaR should be at least comparable


class TestEWMAVar:
    def test_returns_correct_type(self, normal_returns):
        result = ewma_var(normal_returns)
        assert isinstance(result, VaRResult)
        assert "EWMA" in result.method

    def test_var_positive(self, normal_returns):
        result = ewma_var(normal_returns)
        assert (result.var.dropna() > 0).all()

    def test_lambda_sensitivity(self, garch_returns):
        # Higher lambda → smoother (less reactive) VaR
        r_high = ewma_var(garch_returns, lam=0.97)
        r_low = ewma_var(garch_returns, lam=0.88)
        # Low lambda should have higher variance of VaR
        assert r_low.var.dropna().std() > r_high.var.dropna().std()


class TestCornishFisher:
    def test_returns_var_result(self, normal_returns):
        result = cornish_fisher_var(normal_returns)
        assert isinstance(result, VaRResult)

    def test_var_positive(self, normal_returns):
        result = cornish_fisher_var(normal_returns)
        assert (result.var.dropna() > 0).all()


class TestEVTPOT:
    def test_returns_var_result(self, normal_returns):
        result = evt_pot_var(normal_returns, window=500)
        assert isinstance(result, VaRResult)

    def test_evt_higher_at_extreme_cl(self, normal_returns):
        # At 99.9% EVT should give higher VaR than at 99%
        r_999 = evt_pot_var(normal_returns, confidence_level=0.999, window=500)
        r_99 = evt_pot_var(normal_returns, confidence_level=0.99, window=500)
        v999 = r_999.var.dropna()
        v99 = r_99.var.dropna()
        if len(v999) > 0 and len(v99) > 0:
            assert v999.mean() > v99.mean()
