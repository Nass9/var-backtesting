"""
var_models.py
=============
VaR and Expected Shortfall estimation models.

Methods implemented
-------------------
1.  Historical Simulation (HS)              – non-parametric, rolling window
2.  Parametric VaR                          – normal / Student-t distribution
3.  EWMA VaR (RiskMetrics)                  – exponentially-weighted volatility
4.  GARCH(1,1)-t VaR                        – conditional heteroskedasticity + fat tails
5.  Filtered Historical Simulation (FHS)    – McNeil & Frey (2000)
6.  Extreme Value Theory (EVT/POT)          – Peaks-over-Threshold, GPD tail fitting
7.  CAViaR                                  – Quantile regression, Engle & Manganelli (2004)
8.  Cornish-Fisher expansion                – moment-matching for non-normal P&L

All methods return VaR as a *positive* number (i.e. loss convention).
Expected Shortfall (ES) is computed alongside VaR where applicable.

References
----------
- McNeil, A.J. & Frey, R. (2000). Estimation of tail-related risk measures for
  heteroscedastic financial time series: an extreme value approach.
  Journal of Empirical Finance, 7(3-4), 271-300.
- Engle, R.F. & Manganelli, S. (2004). CAViaR: Conditional Autoregressive Value at
  Risk by Regression Quantiles. Journal of Business & Economic Statistics, 22(4), 367-381.
- Christoffersen, P. (1998). Evaluating Interval Forecasts.
  International Economic Review, 39(4), 841-862.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
from scipy import optimize, stats
from scipy.special import gamma as gamma_fn


# ─────────────────────────────────────────────────────────────────────────────
# Data class for results
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class VaRResult:
    """Container for VaR / ES estimates."""
    method: str
    confidence_level: float
    var: pd.Series                      # positive-loss convention
    es: pd.Series | None = None         # Expected Shortfall (if computed)
    params: dict = field(default_factory=dict)  # model-specific parameters

    def summary(self) -> pd.DataFrame:
        df = pd.DataFrame({"VaR": self.var})
        if self.es is not None:
            df["ES"] = self.es
        return df


# ─────────────────────────────────────────────────────────────────────────────
# 1. Historical Simulation
# ─────────────────────────────────────────────────────────────────────────────

def historical_simulation(
    returns: pd.Series,
    confidence_level: float = 0.99,
    window: int = 250,
) -> VaRResult:
    """
    Rolling Historical Simulation VaR and ES.

    Parameters
    ----------
    returns : pd.Series
        Daily P&L or log-returns (negative = loss).
    confidence_level : float
        VaR confidence level (e.g. 0.99 for 99%).
    window : int
        Rolling lookback window in days.

    Returns
    -------
    VaRResult
        VaR and ES series (positive-loss convention), NaN for initial window.
    """
    alpha = 1 - confidence_level

    def _var_es(w: np.ndarray) -> tuple[float, float]:
        q = np.quantile(w, alpha)
        es = -w[w <= q].mean() if (w <= q).any() else np.nan
        return -q, es

    var_vals, es_vals = [], []
    for i in range(len(returns)):
        if i < window:
            var_vals.append(np.nan)
            es_vals.append(np.nan)
        else:
            window_data = returns.iloc[i - window:i].values
            v, e = _var_es(window_data)
            var_vals.append(v)
            es_vals.append(e)

    return VaRResult(
        method="Historical Simulation",
        confidence_level=confidence_level,
        var=pd.Series(var_vals, index=returns.index),
        es=pd.Series(es_vals, index=returns.index),
        params={"window": window},
    )


# ─────────────────────────────────────────────────────────────────────────────
# 2. Parametric VaR
# ─────────────────────────────────────────────────────────────────────────────

def parametric_var(
    returns: pd.Series,
    confidence_level: float = 0.99,
    window: int = 250,
    distribution: Literal["normal", "t"] = "normal",
) -> VaRResult:
    """
    Rolling Parametric VaR under normal or Student-t distribution.

    The Student-t variant fits the degrees-of-freedom parameter via MLE
    on each rolling window, capturing fat tails better than the normal.

    Parameters
    ----------
    distribution : {"normal", "t"}
        Distributional assumption for returns.
    """
    alpha = 1 - confidence_level
    var_vals, es_vals, df_vals = [], [], []

    for i in range(len(returns)):
        if i < window:
            var_vals.append(np.nan)
            es_vals.append(np.nan)
            df_vals.append(np.nan)
            continue

        w = returns.iloc[i - window:i].values
        mu, sigma = w.mean(), w.std(ddof=1)

        if distribution == "normal":
            z = stats.norm.ppf(alpha)
            var = -(mu + sigma * z)
            # ES under normality: ES = mu + sigma * phi(z) / alpha
            es = -(mu - sigma * stats.norm.pdf(z) / alpha)
            df_vals.append(np.nan)
        else:  # Student-t
            df_fit, loc_fit, scale_fit = stats.t.fit(w, floc=mu)
            z = stats.t.ppf(alpha, df=df_fit)
            var = -(loc_fit + scale_fit * z)
            # ES under Student-t (closed form)
            t_pdf_z = stats.t.pdf(z, df=df_fit)
            es = -(loc_fit + scale_fit * (
                (df_fit + z**2) / (df_fit - 1) * t_pdf_z / alpha
            ))
            df_vals.append(df_fit)

        var_vals.append(var)
        es_vals.append(es)

    label = f"Parametric ({distribution})"
    return VaRResult(
        method=label,
        confidence_level=confidence_level,
        var=pd.Series(var_vals, index=returns.index),
        es=pd.Series(es_vals, index=returns.index),
        params={"window": window, "distribution": distribution,
                "fitted_df": pd.Series(df_vals, index=returns.index)},
    )


# ─────────────────────────────────────────────────────────────────────────────
# 3. EWMA VaR (RiskMetrics)
# ─────────────────────────────────────────────────────────────────────────────

def ewma_var(
    returns: pd.Series,
    confidence_level: float = 0.99,
    lam: float = 0.94,
    min_periods: int = 30,
) -> VaRResult:
    """
    EWMA (RiskMetrics) VaR with exponentially-decaying variance.

    sigma²_t = lambda * sigma²_{t-1} + (1 - lambda) * r²_{t-1}

    Parameters
    ----------
    lam : float
        Decay factor (RiskMetrics default: 0.94 for daily data).
    min_periods : int
        Minimum observations before producing estimates.
    """
    alpha = 1 - confidence_level
    z = stats.norm.ppf(alpha)

    # Compute EWMA variance
    ewma_vol = returns.ewm(alpha=1 - lam, min_periods=min_periods).std()

    var = -(returns.shift(1).fillna(0) * 0 + ewma_vol * z)  # mean ≈ 0
    # More precisely: VaR = -z * sigma (assuming zero mean)
    var = -ewma_vol * z
    es = ewma_vol * stats.norm.pdf(z) / alpha

    return VaRResult(
        method="EWMA (RiskMetrics)",
        confidence_level=confidence_level,
        var=var,
        es=es,
        params={"lambda": lam},
    )


# ─────────────────────────────────────────────────────────────────────────────
# 4. GARCH(1,1)-t VaR
# ─────────────────────────────────────────────────────────────────────────────

def _garch_filter(
    returns: np.ndarray,
    omega: float,
    alpha_g: float,
    beta_g: float,
) -> np.ndarray:
    """Compute GARCH(1,1) conditional variances."""
    T = len(returns)
    sigma2 = np.zeros(T)
    sigma2[0] = np.var(returns)
    for t in range(1, T):
        sigma2[t] = omega + alpha_g * returns[t - 1] ** 2 + beta_g * sigma2[t - 1]
    return sigma2


def _garch_neg_loglik(
    params: np.ndarray, returns: np.ndarray, use_t: bool = True
) -> float:
    """Negative log-likelihood for GARCH(1,1) with normal or t-innovations."""
    if use_t:
        omega, alpha_g, beta_g, nu = params
        if nu <= 2.01:
            return 1e10
    else:
        omega, alpha_g, beta_g = params[:3]
        nu = None

    if omega <= 0 or alpha_g <= 0 or beta_g <= 0 or alpha_g + beta_g >= 1:
        return 1e10

    sigma2 = _garch_filter(returns, omega, alpha_g, beta_g)
    if np.any(sigma2 <= 0):
        return 1e10

    if use_t:
        ll = stats.t.logpdf(returns / np.sqrt(sigma2), df=nu) - 0.5 * np.log(sigma2)
    else:
        ll = stats.norm.logpdf(returns / np.sqrt(sigma2)) - 0.5 * np.log(sigma2)

    return -np.sum(ll)


def garch_t_var(
    returns: pd.Series,
    confidence_level: float = 0.99,
    window: int = 500,
    refit_freq: int = 25,
) -> VaRResult:
    """
    GARCH(1,1) with Student-t innovations VaR.

    Captures both volatility clustering (GARCH) and fat tails (t-distribution).
    Parameters are re-estimated every `refit_freq` observations.

    Parameters
    ----------
    refit_freq : int
        Re-estimate GARCH parameters every N observations (costly to do daily).
    """
    alpha = 1 - confidence_level
    var_vals, es_vals = [], []
    stored_params = [0.00001, 0.08, 0.90, 6.0]  # initial guess [omega, a, b, nu]

    for i in range(len(returns)):
        if i < window:
            var_vals.append(np.nan)
            es_vals.append(np.nan)
            continue

        w = returns.iloc[i - window:i].values

        # Re-fit every refit_freq steps
        if (i - window) % refit_freq == 0:
            bounds = [(1e-8, None), (1e-6, 0.5), (1e-6, 0.999), (2.01, 50)]
            result = optimize.minimize(
                _garch_neg_loglik, stored_params, args=(w, True),
                method="L-BFGS-B", bounds=bounds,
                options={"maxiter": 300, "ftol": 1e-9},
            )
            if result.success:
                stored_params = result.x.tolist()

        omega, alpha_g, beta_g, nu = stored_params
        sigma2 = _garch_filter(w, omega, alpha_g, beta_g)
        sigma_next = np.sqrt(
            omega + alpha_g * w[-1] ** 2 + beta_g * sigma2[-1]
        )

        z = stats.t.ppf(alpha, df=nu)
        # Scale: t with df=nu has variance nu/(nu-2) → scale to unit variance
        scale = np.sqrt(nu / (nu - 2))
        var = -sigma_next * z / scale
        t_pdf_z = stats.t.pdf(z, df=nu)
        es = sigma_next / scale * (nu + z**2) / (nu - 1) * t_pdf_z / alpha

        var_vals.append(var)
        es_vals.append(es)

    return VaRResult(
        method="GARCH(1,1)-t",
        confidence_level=confidence_level,
        var=pd.Series(var_vals, index=returns.index),
        es=pd.Series(es_vals, index=returns.index),
        params={"last_garch_params": dict(zip(
            ["omega", "alpha", "beta", "nu"], stored_params))},
    )


# ─────────────────────────────────────────────────────────────────────────────
# 5. Filtered Historical Simulation (FHS)
# ─────────────────────────────────────────────────────────────────────────────

def filtered_historical_simulation(
    returns: pd.Series,
    confidence_level: float = 0.99,
    window: int = 500,
    refit_freq: int = 25,
) -> VaRResult:
    """
    Filtered Historical Simulation (McNeil & Frey, 2000).

    Combines GARCH volatility filtering with Historical Simulation on
    standardised residuals — capturing both volatility clustering and
    the empirical distribution of innovations (no distributional assumption).

    Procedure
    ---------
    1. Fit GARCH(1,1) on the rolling window.
    2. Extract standardised residuals: z_t = r_t / sigma_t.
    3. Apply HS quantile to residuals.
    4. Scale back: VaR = sigma_{t+1} * quantile(z).
    """
    alpha = 1 - confidence_level
    var_vals, es_vals = [], []
    stored_params = [0.00001, 0.08, 0.90]  # [omega, alpha_g, beta_g] — normal innovations

    for i in range(len(returns)):
        if i < window:
            var_vals.append(np.nan)
            es_vals.append(np.nan)
            continue

        w = returns.iloc[i - window:i].values

        # Re-fit GARCH(1,1) with normal innovations
        if (i - window) % refit_freq == 0:
            bounds = [(1e-8, None), (1e-6, 0.5), (1e-6, 0.999)]
            result = optimize.minimize(
                _garch_neg_loglik, stored_params[:3] + [None],
                args=(w, False),
                method="L-BFGS-B", bounds=bounds,
                options={"maxiter": 200},
            )
            if result.success:
                stored_params = result.x[:3].tolist()

        omega, alpha_g, beta_g = stored_params
        sigma2 = _garch_filter(w, omega, alpha_g, beta_g)
        sigma = np.sqrt(sigma2)

        # Standardised residuals
        std_resid = w / sigma

        # Forecast next-period volatility
        sigma_next = np.sqrt(omega + alpha_g * w[-1] ** 2 + beta_g * sigma2[-1])

        # HS on standardised residuals
        q = np.quantile(std_resid, alpha)
        var = -sigma_next * q
        tail = std_resid[std_resid <= q]
        es = -sigma_next * tail.mean() if len(tail) > 0 else np.nan

        var_vals.append(var)
        es_vals.append(es)

    return VaRResult(
        method="Filtered HS (McNeil & Frey 2000)",
        confidence_level=confidence_level,
        var=pd.Series(var_vals, index=returns.index),
        es=pd.Series(es_vals, index=returns.index),
        params={"window": window},
    )


# ─────────────────────────────────────────────────────────────────────────────
# 6. Extreme Value Theory — Peaks-over-Threshold (POT/GPD)
# ─────────────────────────────────────────────────────────────────────────────

def _fit_gpd(exceedances: np.ndarray) -> tuple[float, float]:
    """
    Fit Generalised Pareto Distribution via MLE.
    Returns (xi, beta): shape and scale.
    """
    def neg_ll(params: np.ndarray) -> float:
        xi, beta = params
        if beta <= 0:
            return 1e10
        if xi != 0:
            check = 1 + xi * exceedances / beta
            if np.any(check <= 0):
                return 1e10
            return np.sum(np.log(beta) + (1 + 1 / xi) * np.log(check))
        else:
            return np.sum(np.log(beta) + exceedances / beta)

    result = optimize.minimize(
        neg_ll, [0.1, np.std(exceedances)],
        method="Nelder-Mead",
        options={"maxiter": 1000},
    )
    return result.x[0], result.x[1]


def evt_pot_var(
    returns: pd.Series,
    confidence_level: float = 0.99,
    window: int = 500,
    threshold_quantile: float = 0.90,
) -> VaRResult:
    """
    Extreme Value Theory VaR using Peaks-over-Threshold (POT) method.

    Models the tail of the loss distribution using a Generalised Pareto
    Distribution (GPD) fitted to exceedances above a threshold.
    Appropriate for very high confidence levels (99.9%+) where HS has
    insufficient tail observations.

    Parameters
    ----------
    threshold_quantile : float
        Quantile defining the tail threshold (default: 90th percentile of losses).
    """
    alpha = 1 - confidence_level
    var_vals, es_vals = [], []

    for i in range(len(returns)):
        if i < window:
            var_vals.append(np.nan)
            es_vals.append(np.nan)
            continue

        w = -returns.iloc[i - window:i].values  # losses (positive)
        n = len(w)

        # Threshold: 90th percentile of losses
        u = np.quantile(w, threshold_quantile)
        exceedances = w[w > u] - u
        n_u = len(exceedances)

        if n_u < 10:
            var_vals.append(np.nan)
            es_vals.append(np.nan)
            continue

        try:
            xi, beta = _fit_gpd(exceedances)
        except Exception:
            var_vals.append(np.nan)
            es_vals.append(np.nan)
            continue

        # Semi-parametric VaR (McNeil & Frey, 2000, eq. 3.6)
        var = u + (beta / xi) * ((n / n_u * alpha) ** (-xi) - 1) if xi != 0 \
            else u - beta * np.log(n / n_u * alpha)

        # ES from GPD
        es = (var + beta - xi * u) / (1 - xi) if xi < 1 else np.nan

        var_vals.append(var)
        es_vals.append(es)

    return VaRResult(
        method=f"EVT/POT (GPD, u={threshold_quantile:.0%})",
        confidence_level=confidence_level,
        var=pd.Series(var_vals, index=returns.index),
        es=pd.Series(es_vals, index=returns.index),
        params={"threshold_quantile": threshold_quantile, "window": window},
    )


# ─────────────────────────────────────────────────────────────────────────────
# 7. CAViaR — Conditional Autoregressive Value at Risk
# ─────────────────────────────────────────────────────────────────────────────

def _caviar_symmetric(
    params: np.ndarray, returns: np.ndarray, alpha: float
) -> np.ndarray:
    """Symmetric Absolute Value CAViaR specification."""
    beta1, beta2, beta3 = params
    T = len(returns)
    q = np.zeros(T)
    q[0] = np.quantile(returns, alpha)
    for t in range(1, T):
        q[t] = beta1 + beta2 * q[t - 1] + beta3 * abs(returns[t - 1])
    return q


def _caviar_asymmetric(
    params: np.ndarray, returns: np.ndarray, alpha: float
) -> np.ndarray:
    """Asymmetric Slope CAViaR (separate response to gains and losses)."""
    beta1, beta2, beta3, beta4 = params
    T = len(returns)
    q = np.zeros(T)
    q[0] = np.quantile(returns, alpha)
    for t in range(1, T):
        pos = max(returns[t - 1], 0)
        neg = min(returns[t - 1], 0)
        q[t] = beta1 + beta2 * q[t - 1] + beta3 * pos + beta4 * neg
    return q


def _caviar_rq_loss(q: np.ndarray, returns: np.ndarray, alpha: float) -> float:
    """Regression Quantile (tick) loss function."""
    errors = returns - q
    loss = np.where(errors < 0, (alpha - 1) * errors, alpha * errors)
    return np.mean(loss)


def caviar_var(
    returns: pd.Series,
    confidence_level: float = 0.99,
    spec: Literal["symmetric", "asymmetric"] = "asymmetric",
    window: int = 500,
    refit_freq: int = 50,
) -> VaRResult:
    """
    CAViaR: Conditional Autoregressive Value at Risk (Engle & Manganelli, 2004).

    Estimates VaR directly as a quantile regression of returns on lagged VaR
    and lagged returns — no distributional assumption required.

    The asymmetric specification captures the leverage effect:
    negative returns raise future VaR more than positive returns of equal magnitude.

    Specifications
    --------------
    - "symmetric"  : VaR_t = b1 + b2*VaR_{t-1} + b3*|r_{t-1}|
    - "asymmetric" : VaR_t = b1 + b2*VaR_{t-1} + b3*max(r_{t-1},0) + b4*min(r_{t-1},0)
    """
    alpha = 1 - confidence_level
    var_vals = []
    stored_params = None

    for i in range(len(returns)):
        if i < window:
            var_vals.append(np.nan)
            continue

        w = returns.iloc[i - window:i].values

        if (i - window) % refit_freq == 0 or stored_params is None:
            if spec == "asymmetric":
                x0 = stored_params if stored_params is not None else [
                    np.quantile(w, alpha) * 0.1, 0.9, 0.05, -0.05
                ]
                def obj(p):
                    return _caviar_rq_loss(_caviar_asymmetric(p, w, alpha), w, alpha)
            else:
                x0 = stored_params if stored_params is not None else [
                    np.quantile(w, alpha) * 0.1, 0.9, 0.05
                ]
                def obj(p):
                    return _caviar_rq_loss(_caviar_symmetric(p, w, alpha), w, alpha)

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = optimize.minimize(obj, x0, method="Nelder-Mead",
                                        options={"maxiter": 2000, "xatol": 1e-6})
            if res.success:
                stored_params = res.x

        if stored_params is None:
            var_vals.append(np.nan)
            continue

        # Forecast one step ahead
        if spec == "asymmetric":
            q_series = _caviar_asymmetric(stored_params, w, alpha)
        else:
            q_series = _caviar_symmetric(stored_params, w, alpha)

        var_vals.append(-q_series[-1])

    return VaRResult(
        method=f"CAViaR ({spec})",
        confidence_level=confidence_level,
        var=pd.Series(var_vals, index=returns.index),
        es=None,  # CAViaR does not directly produce ES
        params={"spec": spec, "last_params": stored_params},
    )


# ─────────────────────────────────────────────────────────────────────────────
# 8. Cornish-Fisher Expansion
# ─────────────────────────────────────────────────────────────────────────────

def cornish_fisher_var(
    returns: pd.Series,
    confidence_level: float = 0.99,
    window: int = 250,
) -> VaRResult:
    """
    Cornish-Fisher VaR using higher-moment expansion.

    Adjusts the normal quantile z_alpha using skewness (S) and excess
    kurtosis (K) of the empirical return distribution:

        z_CF = z + (z²-1)·S/6 + (z³-3z)·K/24 - (2z³-5z)·S²/36

    Parameters
    ----------
    confidence_level : float
        VaR confidence level.
    """
    alpha = 1 - confidence_level
    z = stats.norm.ppf(alpha)
    var_vals, es_vals = [], []

    for i in range(len(returns)):
        if i < window:
            var_vals.append(np.nan)
            es_vals.append(np.nan)
            continue

        w = returns.iloc[i - window:i].values
        mu = w.mean()
        sigma = w.std(ddof=1)
        s = stats.skew(w)       # skewness
        k = stats.kurtosis(w)   # excess kurtosis

        # Cornish-Fisher adjusted quantile
        z_cf = (z
                + (z**2 - 1) * s / 6
                + (z**3 - 3 * z) * k / 24
                - (2 * z**3 - 5 * z) * s**2 / 36)

        var = -(mu + sigma * z_cf)
        # ES: numerical integration over the CF-adjusted density
        alphas = np.linspace(1e-6, alpha, 500)
        zs = stats.norm.ppf(alphas)
        z_cfs = (zs + (zs**2 - 1) * s / 6 + (zs**3 - 3 * zs) * k / 24
                 - (2 * zs**3 - 5 * zs) * s**2 / 36)
        quantiles = mu + sigma * z_cfs
        es = -np.mean(quantiles)

        var_vals.append(var)
        es_vals.append(es)

    return VaRResult(
        method="Cornish-Fisher",
        confidence_level=confidence_level,
        var=pd.Series(var_vals, index=returns.index),
        es=pd.Series(es_vals, index=returns.index),
        params={"window": window},
    )


# ─────────────────────────────────────────────────────────────────────────────
# Convenience: run all models
# ─────────────────────────────────────────────────────────────────────────────

def run_all_models(
    returns: pd.Series,
    confidence_level: float = 0.99,
    window: int = 250,
    include_slow: bool = False,
) -> dict[str, VaRResult]:
    """
    Run all VaR models and return results as a dictionary.

    Parameters
    ----------
    include_slow : bool
        If True, include GARCH-t, FHS and CAViaR (slower to fit).
    """
    models: dict[str, VaRResult] = {
        "HS":             historical_simulation(returns, confidence_level, window),
        "Parametric-N":   parametric_var(returns, confidence_level, window, "normal"),
        "Parametric-t":   parametric_var(returns, confidence_level, window, "t"),
        "EWMA":           ewma_var(returns, confidence_level),
        "Cornish-Fisher": cornish_fisher_var(returns, confidence_level, window),
        "EVT/POT":        evt_pot_var(returns, confidence_level, window),
    }
    if include_slow:
        models["GARCH-t"] = garch_t_var(returns, confidence_level, window)
        models["FHS"]     = filtered_historical_simulation(returns, confidence_level, window)
        models["CAViaR"]  = caviar_var(returns, confidence_level)
    return models
