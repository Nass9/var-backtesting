"""
utils.py
========
Data generation and plotting utilities for VaR backtesting.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import stats


# ─────────────────────────────────────────────────────────────────────────────
# Synthetic P&L generators
# ─────────────────────────────────────────────────────────────────────────────

def generate_normal_returns(
    n: int = 1000,
    mu: float = 0.0,
    sigma: float = 0.01,
    seed: int = 42,
) -> pd.Series:
    """Normal i.i.d. returns — baseline (well-specified model scenario)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-02", periods=n)
    return pd.Series(rng.normal(mu, sigma, n), index=dates, name="returns")


def generate_t_returns(
    n: int = 1000,
    df: float = 5.0,
    sigma: float = 0.01,
    seed: int = 42,
) -> pd.Series:
    """Student-t returns — fat tails scenario."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-02", periods=n)
    # Scale so variance matches sigma
    scale = sigma * np.sqrt((df - 2) / df)
    r = stats.t.rvs(df=df, scale=scale, size=n, random_state=rng.integers(1e9))
    return pd.Series(r, index=dates, name="returns")


def generate_garch_returns(
    n: int = 1000,
    omega: float = 1e-6,
    alpha: float = 0.08,
    beta: float = 0.90,
    sigma0: float = 0.01,
    seed: int = 42,
    innovations: str = "normal",
    df: float = 7.0,
) -> pd.Series:
    """
    GARCH(1,1) returns — volatility clustering scenario.

    Parameters
    ----------
    innovations : {"normal", "t"}
        Distribution of standardised innovations.
    df : float
        Degrees of freedom (only used if innovations="t").
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-02", periods=n)
    returns = np.zeros(n)
    sigma2 = sigma0**2

    for t in range(n):
        if innovations == "t":
            z = stats.t.rvs(df=df, random_state=rng.integers(1e9)) / np.sqrt(df / (df - 2))
        else:
            z = rng.standard_normal()
        returns[t] = np.sqrt(sigma2) * z
        sigma2 = omega + alpha * returns[t]**2 + beta * sigma2

    return pd.Series(returns, index=dates, name="returns")


def generate_stress_scenario(
    base_returns: pd.Series,
    stress_start: str,
    stress_length: int = 60,
    stress_multiplier: float = 3.0,
    seed: int = 99,
) -> pd.Series:
    """
    Inject a stress episode (volatility spike) into a return series.

    Useful for testing traffic light model behaviour under crisis conditions.
    """
    rng = np.random.default_rng(seed)
    r = base_returns.copy()
    start_idx = r.index.get_loc(stress_start) if stress_start in r.index else \
                r.index.searchsorted(pd.Timestamp(stress_start))
    end_idx = min(start_idx + stress_length, len(r))
    stress_slice = r.iloc[start_idx:end_idx]
    r.iloc[start_idx:end_idx] = (
        stress_slice * stress_multiplier
        + rng.normal(0, stress_slice.std() * stress_multiplier * 0.5,
                     size=end_idx - start_idx)
    )
    return r


# ─────────────────────────────────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────────────────────────────────

ZONE_PALETTE = {"Green": "#2ecc71", "Amber": "#f39c12", "Red": "#e74c3c"}


def plot_var_comparison(
    returns: pd.Series,
    var_results: dict,
    title: str = "VaR Model Comparison",
    figsize: tuple = (14, 6),
    ax=None,
) -> plt.Axes:
    """
    Plot realised P&L against multiple VaR forecasts.

    Parameters
    ----------
    var_results : dict
        {model_name: VaRResult} from var_models.py
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)

    ax.bar(returns.index, returns.values, color=np.where(returns < 0, "#e74c3c", "#2ecc71"),
           alpha=0.4, width=1.0, label="P&L")

    colors = plt.cm.tab10(np.linspace(0, 1, len(var_results)))
    for (name, result), color in zip(var_results.items(), colors):
        ax.plot(result.var.index, -result.var.values, lw=1.5,
                color=color, label=f"{name} VaR")

    ax.axhline(0, color="black", lw=0.5)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_ylabel("P&L / VaR")
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(True, alpha=0.3)
    return ax


def plot_exceptions(
    returns: pd.Series,
    var: pd.Series,
    model_name: str = "Model",
    figsize: tuple = (14, 5),
    ax=None,
) -> plt.Axes:
    """Plot P&L with VaR forecast and highlighted exception days."""
    from .backtesting_tests import get_exceptions

    exceptions = get_exceptions(returns, var)
    exc_dates = exceptions[exceptions == 1].index

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)

    ax.bar(returns.index, returns.values,
           color=np.where(returns < 0, "#95a5a6", "#2ecc71"),
           alpha=0.5, width=1.0, label="P&L")

    ax.plot(var.index, -var.values, color="#2980b9", lw=1.5, label="99% VaR")

    for d in exc_dates:
        ax.axvline(d, color="#e74c3c", alpha=0.6, lw=1.2)

    ax.scatter(exc_dates, returns[exc_dates], color="#e74c3c",
               zorder=5, s=30, label=f"Exceptions (n={len(exc_dates)})")

    ax.set_title(f"{model_name} — VaR Exceptions", fontsize=13, fontweight="bold")
    ax.set_ylabel("P&L / −VaR")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    return ax


def plot_traffic_light(
    rolling_tl: pd.DataFrame,
    figsize: tuple = (14, 4),
    ax=None,
) -> plt.Axes:
    """Plot rolling traffic light zone and exception count over time."""
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)

    ax2 = ax.twinx()
    ax2.plot(rolling_tl.index, rolling_tl["n_exceptions"],
             color="#7f8c8d", lw=1.0, alpha=0.7, label="Rolling exceptions")
    ax2.axhline(4.5, color=ZONE_PALETTE["Amber"], ls="--", lw=1.0, label="Amber threshold")
    ax2.axhline(9.5, color=ZONE_PALETTE["Red"], ls="--", lw=1.0, label="Red threshold")
    ax2.set_ylabel("# Exceptions (250d window)", fontsize=9)

    # Background shading by zone
    for i in range(len(rolling_tl)):
        zone = rolling_tl["zone"].iloc[i]
        ax.axvspan(rolling_tl.index[i],
                   rolling_tl.index[min(i + 1, len(rolling_tl) - 1)],
                   alpha=0.15, color=ZONE_PALETTE[zone])

    # Legend for zones
    patches = [mpatches.Patch(color=ZONE_PALETTE[z], alpha=0.4, label=f"{z} zone")
               for z in ["Green", "Amber", "Red"]]
    ax.legend(handles=patches, loc="upper left", fontsize=8)
    ax2.legend(loc="upper right", fontsize=8)
    ax.set_yticks([])
    ax.set_title("Rolling Basel Traffic Light", fontsize=13, fontweight="bold")
    ax.grid(False)
    return ax


def plot_backtest_summary(
    backtest_suites: dict,
    figsize: tuple = (10, 5),
) -> plt.Figure:
    """
    Heatmap of p-values across models and tests.

    Green = p-value > 0.05 (model passes test)
    Red   = p-value ≤ 0.05 (model rejected)
    """
    import matplotlib.colors as mcolors

    rows, cols = [], []
    p_matrix = {}

    for model_name, suite in backtest_suites.items():
        rows.append(model_name)
        for result in suite.results:
            if result.test_name not in cols:
                cols.append(result.test_name)
            p_matrix[(model_name, result.test_name)] = result.p_value

    data = np.array([
        [p_matrix.get((m, t), np.nan) for t in cols]
        for m in rows
    ])

    fig, ax = plt.subplots(figsize=figsize)
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "rg", ["#e74c3c", "#f39c12", "#2ecc71"], N=100
    )
    im = ax.imshow(data, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    plt.colorbar(im, ax=ax, label="p-value")

    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=30, ha="right", fontsize=9)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows, fontsize=9)

    for i in range(len(rows)):
        for j in range(len(cols)):
            val = data[i, j]
            text = f"{val:.2f}" if not np.isnan(val) else "N/A"
            ax.text(j, i, text, ha="center", va="center", fontsize=8,
                    color="white" if val < 0.3 or np.isnan(val) else "black")

    ax.set_title("Backtesting p-values by Model and Test\n(green = model passes, red = rejected)",
                 fontsize=11, fontweight="bold")
    ax.axhline(-0.5, color="black", lw=0.5)
    plt.tight_layout()
    return fig
