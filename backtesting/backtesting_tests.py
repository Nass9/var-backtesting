"""
backtesting_tests.py
====================
Statistical tests for VaR and Expected Shortfall backtesting.

Tests implemented
-----------------
VaR tests (frequency-based):
  1. Kupiec (1995)           – Proportion of Failures (POF)
  2. Christoffersen (1998)   – Conditional Coverage (CC) = Independence + POF
  3. Engle & Manganelli (2004) – Dynamic Quantile (DQ) test

ES tests (regression-based / moment-based):
  4. Acerbi & Szekely (2014) – Z1 and Z2 ES backtests
  5. McNeil & Frey (2000)    – Standardised residuals bootstrap ES test

All tests return a TestResult dataclass with:
  - statistic: test statistic value
  - p_value: p-value (None where asymptotic distribution unavailable)
  - reject_h0: bool (at given significance level)
  - n_exceptions: number of VaR breaches (where applicable)

References
----------
- Kupiec, P. (1995). Techniques for Verifying the Accuracy of Risk Measurement Models.
  Journal of Derivatives, 3(2), 73-84.
- Christoffersen, P. (1998). Evaluating Interval Forecasts.
  International Economic Review, 39(4), 841-862.
- Engle, R.F. & Manganelli, S. (2004). CAViaR: Conditional Autoregressive Value at
  Risk by Regression Quantiles. JBES, 22(4), 367-381.
- Acerbi, C. & Szekely, B. (2014). Back-testing Expected Shortfall.
  Risk Magazine, November 2014.
- McNeil, A.J. & Frey, R. (2000). Estimation of tail-related risk measures.
  Journal of Empirical Finance, 7(3-4), 271-300.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats


# ─────────────────────────────────────────────────────────────────────────────
# Result dataclass
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class TestResult:
    """Container for a single backtesting test result."""
    test_name: str
    statistic: float
    p_value: Optional[float]
    reject_h0: bool
    significance_level: float = 0.05
    n_exceptions: Optional[int] = None
    n_observations: Optional[int] = None
    details: dict = field(default_factory=dict)

    def __repr__(self) -> str:
        reject = "REJECT H0 ✗" if self.reject_h0 else "FAIL TO REJECT H0 ✓"
        pv = f"{self.p_value:.4f}" if self.p_value is not None else "N/A"
        exc = f" | Exceptions: {self.n_exceptions}/{self.n_observations}" \
              if self.n_exceptions is not None else ""
        return (f"[{self.test_name}] stat={self.statistic:.4f} | "
                f"p-value={pv}{exc} | {reject}")


@dataclass
class BacktestSuite:
    """Collection of test results for a given VaR model."""
    model_name: str
    confidence_level: float
    results: list[TestResult] = field(default_factory=list)

    def summary(self) -> pd.DataFrame:
        rows = []
        for r in self.results:
            rows.append({
                "Test": r.test_name,
                "Statistic": round(r.statistic, 4),
                "p-value": round(r.p_value, 4) if r.p_value is not None else None,
                "Reject H0": r.reject_h0,
                "Exceptions": r.n_exceptions,
            })
        return pd.DataFrame(rows).set_index("Test")

    def any_rejected(self) -> bool:
        return any(r.reject_h0 for r in self.results)


# ─────────────────────────────────────────────────────────────────────────────
# Helper: compute exception indicator series
# ─────────────────────────────────────────────────────────────────────────────

def get_exceptions(
    returns: pd.Series,
    var: pd.Series,
) -> pd.Series:
    """
    Compute binary exception indicator: 1 if loss exceeds VaR, else 0.

    Parameters
    ----------
    returns : pd.Series
        Realised P&L (negative = loss).
    var : pd.Series
        Forecast VaR (positive loss convention, aligned with returns index).

    Returns
    -------
    pd.Series
        Binary indicator I_t = 1{-r_t > VaR_t}.
    """
    aligned = pd.concat([-returns, var], axis=1, sort=False).dropna()
    aligned.columns = ["loss", "var"]
    return (aligned["loss"] > aligned["var"]).astype(int)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Kupiec (1995) — Proportion of Failures (POF)
# ─────────────────────────────────────────────────────────────────────────────

def kupiec_pof(
    returns: pd.Series,
    var: pd.Series,
    confidence_level: float = 0.99,
    significance_level: float = 0.05,
) -> TestResult:
    """
    Kupiec Proportion of Failures (POF) test.

    H0: The observed exception rate equals the theoretical rate (1 - confidence_level).

    LR_pof = -2 * log[ p^x * (1-p)^(T-x) / (x/T)^x * (1-x/T)^(T-x) ]
           ~ chi²(1) under H0.

    Parameters
    ----------
    confidence_level : float
        VaR confidence level (e.g. 0.99).
    significance_level : float
        Test significance level (default: 5%).
    """
    alpha = 1 - confidence_level
    exceptions = get_exceptions(returns, var)
    T = len(exceptions)
    x = exceptions.sum()
    p_hat = x / T  # observed exception rate

    if p_hat == 0:
        # Perfect model or too few exceptions → log-lik undefined
        lr = 2 * T * np.log(1 / (1 - alpha))
    elif p_hat == 1:
        lr = np.inf
    else:
        ll_unrestricted = x * np.log(p_hat) + (T - x) * np.log(1 - p_hat)
        ll_restricted = x * np.log(alpha) + (T - x) * np.log(1 - alpha)
        lr = -2 * (ll_restricted - ll_unrestricted)

    p_value = 1 - stats.chi2.cdf(lr, df=1)

    return TestResult(
        test_name="Kupiec POF",
        statistic=lr,
        p_value=p_value,
        reject_h0=p_value < significance_level,
        significance_level=significance_level,
        n_exceptions=int(x),
        n_observations=T,
        details={
            "expected_exceptions": round(alpha * T, 2),
            "observed_rate": round(p_hat, 4),
            "theoretical_rate": alpha,
        },
    )


# ─────────────────────────────────────────────────────────────────────────────
# 2. Christoffersen (1998) — Conditional Coverage
# ─────────────────────────────────────────────────────────────────────────────

def christoffersen_cc(
    returns: pd.Series,
    var: pd.Series,
    confidence_level: float = 0.99,
    significance_level: float = 0.05,
) -> tuple[TestResult, TestResult, TestResult]:
    """
    Christoffersen (1998) Conditional Coverage test.

    Decomposes into two independent components:
      - LR_ind : Independence test (exceptions should not cluster)
      - LR_pof : Proportion of Failures (Kupiec)
      - LR_cc  : Conditional Coverage = LR_ind + LR_pof ~ chi²(2)

    Returns
    -------
    (pof_result, independence_result, cc_result) : tuple of TestResult
    """
    alpha = 1 - confidence_level
    exceptions = get_exceptions(returns, var)
    T = len(exceptions)

    # Transition counts
    ex = exceptions.values
    n00 = np.sum((ex[:-1] == 0) & (ex[1:] == 0))
    n01 = np.sum((ex[:-1] == 0) & (ex[1:] == 1))
    n10 = np.sum((ex[:-1] == 1) & (ex[1:] == 0))
    n11 = np.sum((ex[:-1] == 1) & (ex[1:] == 1))

    x = exceptions.sum()
    p_hat = x / T

    # Transition probabilities
    pi01 = n01 / max(n00 + n01, 1)
    pi11 = n11 / max(n10 + n11, 1)
    pi = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)

    # LR_ind
    with np.errstate(divide="ignore", invalid="ignore"):
        ll_ind = (n00 * np.log(max(1 - pi01, 1e-10))
                  + n01 * np.log(max(pi01, 1e-10))
                  + n10 * np.log(max(1 - pi11, 1e-10))
                  + n11 * np.log(max(pi11, 1e-10)))
        ll_ind_null = ((n00 + n10) * np.log(max(1 - pi, 1e-10))
                       + (n01 + n11) * np.log(max(pi, 1e-10)))
    lr_ind = -2 * (ll_ind_null - ll_ind)
    p_ind = 1 - stats.chi2.cdf(max(lr_ind, 0), df=1)

    # LR_pof (Kupiec)
    pof = kupiec_pof(returns, var, confidence_level, significance_level)

    # LR_cc = LR_pof + LR_ind
    lr_cc = pof.statistic + lr_ind
    p_cc = 1 - stats.chi2.cdf(max(lr_cc, 0), df=2)

    ind_result = TestResult(
        test_name="Christoffersen Independence",
        statistic=lr_ind,
        p_value=p_ind,
        reject_h0=p_ind < significance_level,
        significance_level=significance_level,
        n_exceptions=int(x),
        n_observations=T,
        details={"pi01": round(pi01, 4), "pi11": round(pi11, 4),
                 "pi": round(pi, 4),
                 "transition_matrix": {"n00": int(n00), "n01": int(n01),
                                       "n10": int(n10), "n11": int(n11)}},
    )

    cc_result = TestResult(
        test_name="Christoffersen CC",
        statistic=lr_cc,
        p_value=p_cc,
        reject_h0=p_cc < significance_level,
        significance_level=significance_level,
        n_exceptions=int(x),
        n_observations=T,
    )

    return pof, ind_result, cc_result


# ─────────────────────────────────────────────────────────────────────────────
# 3. Dynamic Quantile (DQ) Test — Engle & Manganelli (2004)
# ─────────────────────────────────────────────────────────────────────────────

def dynamic_quantile(
    returns: pd.Series,
    var: pd.Series,
    confidence_level: float = 0.99,
    significance_level: float = 0.05,
    n_lags: int = 4,
) -> TestResult:
    """
    Dynamic Quantile (DQ) test for VaR adequacy.

    Tests whether the "hit" sequence I_t = 1{loss_t > VaR_t} - alpha
    is uncorrelated with lagged hits and the contemporaneous VaR forecast.

    Regression: Hit_t = b0 + b1*Hit_{t-1} + ... + bk*Hit_{t-k} + b_{k+1}*VaR_t + e_t

    Under H0 (correct VaR model): DQ ~ chi²(k+2) where k = n_lags.

    Parameters
    ----------
    n_lags : int
        Number of lagged hit indicators to include (default: 4).
    """
    alpha = 1 - confidence_level
    exceptions = get_exceptions(returns, var)

    # Align (sort=False suppresses pandas FutureWarning on DatetimeIndex concat)
    df = pd.concat([exceptions, var], axis=1, sort=False).dropna()
    df.columns = ["hit", "var"]
    df["hit_demean"] = df["hit"] - alpha

    # Build regressor matrix: [1, Hit_{t-1}, ..., Hit_{t-k}, VaR_t]
    T = len(df)
    n = T - n_lags
    if n < n_lags + 10:
        return TestResult(
            test_name="Dynamic Quantile (DQ)",
            statistic=np.nan, p_value=np.nan,
            reject_h0=False, significance_level=significance_level,
            details={"error": "Insufficient observations"},
        )

    hits = df["hit_demean"].values[n_lags:]          # shape (n,)
    X = np.ones((n, n_lags + 2))
    for j in range(n_lags):
        # lag (j+1): hit_demean[t - j - 1] for t = n_lags ... T-1
        X[:, j + 1] = df["hit_demean"].values[n_lags - j - 1 : T - j - 1]
    X[:, -1] = df["var"].values[n_lags:]             # contemporaneous VaR

    # OLS: DQ = (X'X)^{-1} X' hit, then Wald statistic
    try:
        XtX_inv = np.linalg.inv(X.T @ X)
        beta = XtX_inv @ X.T @ hits
        fitted = X @ beta
        resid = hits - fitted
        sigma2 = np.dot(resid, resid) / (n - n_lags - 2)

        # DQ statistic: beta' (X'X) beta / sigma² / (n_lags+2)
        dq = (beta @ X.T @ X @ beta) / (alpha * (1 - alpha))
    except np.linalg.LinAlgError:
        return TestResult(
            test_name="Dynamic Quantile (DQ)",
            statistic=np.nan, p_value=np.nan,
            reject_h0=False, significance_level=significance_level,
        )

    df_dq = n_lags + 2
    p_value = 1 - stats.chi2.cdf(dq, df=df_dq)

    return TestResult(
        test_name="Dynamic Quantile (DQ)",
        statistic=dq,
        p_value=p_value,
        reject_h0=p_value < significance_level,
        significance_level=significance_level,
        n_exceptions=int(exceptions.sum()),
        n_observations=len(exceptions.dropna()),
        details={"n_lags": n_lags, "df": df_dq},
    )


# ─────────────────────────────────────────────────────────────────────────────
# 4. Acerbi & Szekely (2014) — ES Backtests Z1 and Z2
# ─────────────────────────────────────────────────────────────────────────────

def acerbi_szekely_z1(
    returns: pd.Series,
    var: pd.Series,
    es: pd.Series,
    confidence_level: float = 0.99,
    significance_level: float = 0.05,
    n_simulations: int = 1000,
) -> TestResult:
    """
    Acerbi & Szekely (2014) Z1 ES backtest.

    Z1 = (1/T) * sum_{t: I_t=1} [ r_t / ES_t ] / alpha + 1

    Under a correctly specified model, E[Z1] = 0 and Z1 < 0 indicates
    ES underestimation. Critical values from simulation.

    Parameters
    ----------
    n_simulations : int
        Number of Monte Carlo simulations for critical values.
    """
    alpha = 1 - confidence_level

    df = pd.concat([-returns, var, es], axis=1, sort=False).dropna()
    df.columns = ["loss", "var", "es"]
    T = len(df)

    exceptions_mask = df["loss"] > df["var"]
    n_exc = exceptions_mask.sum()

    if n_exc == 0:
        return TestResult(
            test_name="Acerbi-Szekely Z1",
            statistic=0.0, p_value=1.0, reject_h0=False,
            significance_level=significance_level,
            n_exceptions=0, n_observations=T,
        )

    # Z1 statistic
    z1 = (df.loc[exceptions_mask, "loss"] / df.loc[exceptions_mask, "es"]).sum()
    z1 = z1 / (T * alpha) - 1

    # Monte Carlo p-value under H0 (uniform exception timing)
    z1_null = []
    for _ in range(n_simulations):
        exc_idx = np.random.choice(T, size=max(1, int(alpha * T)), replace=False)
        # Under H0: losses in exception periods distributed as conditional on loss > VaR
        # Simplified: draw from uniform(0, ES) as proxy
        null_losses = df["es"].values[exc_idx] * np.random.uniform(1, 1.5, size=len(exc_idx))
        null_es = df["es"].values[exc_idx]
        z1_null.append(np.mean(null_losses / null_es) / alpha - 1)

    p_value = np.mean(np.array(z1_null) <= z1)

    return TestResult(
        test_name="Acerbi-Szekely Z1",
        statistic=z1,
        p_value=p_value,
        reject_h0=p_value < significance_level,
        significance_level=significance_level,
        n_exceptions=int(n_exc),
        n_observations=T,
        details={"interpretation": "Z1 < 0 → ES underestimated"},
    )


def acerbi_szekely_z2(
    returns: pd.Series,
    es: pd.Series,
    confidence_level: float = 0.99,
    significance_level: float = 0.05,
    n_simulations: int = 1000,
) -> TestResult:
    """
    Acerbi & Szekely (2014) Z2 ES backtest.

    Z2 = (1 / (T * alpha)) * sum_t [ r_t * I{r_t < 0} / ES_t ] + 1

    More powerful than Z1 — uses all loss observations, not just exceptions.
    Critical values from simulation.
    """
    alpha = 1 - confidence_level

    df = pd.concat([-returns, es], axis=1, sort=False).dropna()
    df.columns = ["loss", "es"]
    T = len(df)

    # Z2 uses all losses (not just exceptions)
    z2_terms = np.where(df["loss"] > 0, df["loss"] / df["es"], 0)
    z2 = np.sum(z2_terms) / (T * alpha) - 1

    # Monte Carlo p-value
    z2_null = []
    for _ in range(n_simulations):
        # Under H0: scaled uniform draws
        null_losses = df["es"].values * np.random.exponential(alpha, T)
        null_mask = null_losses > 0
        z2_null.append(np.sum(null_losses[null_mask] / df["es"].values[null_mask])
                       / (T * alpha) - 1)

    p_value = np.mean(np.array(z2_null) <= z2)

    return TestResult(
        test_name="Acerbi-Szekely Z2",
        statistic=z2,
        p_value=p_value,
        reject_h0=p_value < significance_level,
        significance_level=significance_level,
        n_observations=T,
        details={"interpretation": "Z2 < 0 → ES underestimated (uses all losses)"},
    )


# ─────────────────────────────────────────────────────────────────────────────
# 5. McNeil & Frey (2000) Bootstrap ES Test
# ─────────────────────────────────────────────────────────────────────────────

def mcneil_frey_es_test(
    returns: pd.Series,
    var: pd.Series,
    es: pd.Series,
    confidence_level: float = 0.99,
    significance_level: float = 0.05,
    n_bootstrap: int = 1000,
) -> TestResult:
    """
    McNeil & Frey (2000) bootstrap test for ES adequacy.

    On exception days, the standardised residual r_t / ES_t should have
    mean equal to -alpha (negative, as loss). Test statistic:
        psi = (1/N_exc) * sum_{t: exception} (r_t / ES_t) + alpha

    Under H0: E[psi] = 0. Bootstrap p-value from resampling exception residuals.
    """
    alpha = 1 - confidence_level

    df = pd.concat([-returns, var, es], axis=1, sort=False).dropna()
    df.columns = ["loss", "var", "es"]

    exceptions_mask = df["loss"] > df["var"]
    n_exc = exceptions_mask.sum()

    if n_exc < 5:
        return TestResult(
            test_name="McNeil-Frey Bootstrap ES",
            statistic=np.nan, p_value=np.nan, reject_h0=False,
            significance_level=significance_level,
            n_exceptions=int(n_exc),
            details={"warning": "Too few exceptions for reliable test"},
        )

    exc_resid = (df.loc[exceptions_mask, "loss"] / df.loc[exceptions_mask, "es"]).values
    psi = exc_resid.mean() - alpha

    # Bootstrap distribution under H0 (resample residuals, recentre at alpha)
    psi_boot = []
    for _ in range(n_bootstrap):
        sample = np.random.choice(exc_resid, size=n_exc, replace=True)
        psi_boot.append(sample.mean() - exc_resid.mean())  # recentred

    p_value = np.mean(np.array(psi_boot) >= psi)

    return TestResult(
        test_name="McNeil-Frey Bootstrap ES",
        statistic=psi,
        p_value=p_value,
        reject_h0=p_value < significance_level,
        significance_level=significance_level,
        n_exceptions=int(n_exc),
        n_observations=len(df),
        details={
            "mean_exc_residual": round(float(exc_resid.mean()), 4),
            "expected_under_H0": alpha,
        },
    )


# ─────────────────────────────────────────────────────────────────────────────
# Convenience: run full backtest suite on a VaRResult
# ─────────────────────────────────────────────────────────────────────────────

def run_backtest_suite(
    returns: pd.Series,
    var_result,                     # VaRResult from var_models
    significance_level: float = 0.05,
    run_es_tests: bool = True,
) -> BacktestSuite:
    """
    Run the full battery of VaR (and optionally ES) tests on a VaRResult.

    Parameters
    ----------
    var_result : VaRResult
        Output from any model in var_models.py.
    significance_level : float
        Significance level for all tests.
    run_es_tests : bool
        If True and ES is available, run ES backtests.
    """
    cl = var_result.confidence_level
    suite = BacktestSuite(model_name=var_result.method, confidence_level=cl)

    # VaR tests
    pof, ind, cc = christoffersen_cc(returns, var_result.var, cl, significance_level)
    suite.results.extend([pof, ind, cc])

    dq = dynamic_quantile(returns, var_result.var, cl, significance_level)
    suite.results.append(dq)

    # ES tests (if ES is available)
    if run_es_tests and var_result.es is not None:
        z1 = acerbi_szekely_z1(returns, var_result.var, var_result.es, cl, significance_level)
        z2 = acerbi_szekely_z2(returns, var_result.es, cl, significance_level)
        mf = mcneil_frey_es_test(returns, var_result.var, var_result.es, cl, significance_level)
        suite.results.extend([z1, z2, mf])

    return suite
