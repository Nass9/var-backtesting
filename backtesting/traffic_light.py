"""
traffic_light.py
================
Basel II / Basel III VaR Traffic Light Framework.

The traffic light classifies a model's backtesting performance over a
250-trading-day window based on the number of exceptions (days when
realised loss exceeds the 99% VaR forecast).

Zones
-----
Green  : 0–4 exceptions    → model acceptable, no penalty
Amber  : 5–9 exceptions    → investigation required, scaling multiplier increases
Red    : ≥10 exceptions    → model likely inadequate, maximum penalty applied

The scaling multiplier k is added to the minimum multiplier of 3 to give the
VaR capital multiplier: MC = (3 + k) applied to the 60-day average VaR.

Reference
---------
Basel Committee on Banking Supervision (1996, updated 2019).
"Supervisory framework for the use of 'backtesting' in conjunction with the
internal models approach to market risk capital requirements."
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
from scipy import stats

from .backtesting_tests import get_exceptions


# ─────────────────────────────────────────────────────────────────────────────
# Basel penalty table (BCBS 1996, Table 1)
# ─────────────────────────────────────────────────────────────────────────────

BASEL_PENALTY_TABLE: dict[int, dict] = {
    0:  {"zone": "Green", "k_add": 0.00, "multiplier": 3.00},
    1:  {"zone": "Green", "k_add": 0.00, "multiplier": 3.00},
    2:  {"zone": "Green", "k_add": 0.00, "multiplier": 3.00},
    3:  {"zone": "Green", "k_add": 0.00, "multiplier": 3.00},
    4:  {"zone": "Green", "k_add": 0.00, "multiplier": 3.00},
    5:  {"zone": "Amber", "k_add": 0.40, "multiplier": 3.40},
    6:  {"zone": "Amber", "k_add": 0.50, "multiplier": 3.50},
    7:  {"zone": "Amber", "k_add": 0.65, "multiplier": 3.65},
    8:  {"zone": "Amber", "k_add": 0.75, "multiplier": 3.75},
    9:  {"zone": "Amber", "k_add": 0.85, "multiplier": 3.85},
}
RED_THRESHOLD = 10
RED_ENTRY = {"zone": "Red", "k_add": 1.00, "multiplier": 4.00}

ZONE_COLORS = {"Green": "\033[92m", "Amber": "\033[93m", "Red": "\033[91m"}
RESET = "\033[0m"


# ─────────────────────────────────────────────────────────────────────────────
# Data class
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class TrafficLightResult:
    """Basel traffic light classification for a given period."""
    n_exceptions: int
    n_observations: int
    zone: Literal["Green", "Amber", "Red"]
    k_add: float              # additive penalty to base multiplier of 3
    multiplier: float         # final VaR capital multiplier (3 + k_add)
    p_value_green: float      # P(X ≥ n_exc | model correct) — Kupiec probability
    p_cumulative: dict = field(default_factory=dict)  # P(X ≤ k) for k=0..15

    def __repr__(self) -> str:
        color = ZONE_COLORS.get(self.zone, "")
        return (
            f"\n{'='*55}\n"
            f"  Basel Traffic Light Result\n"
            f"{'='*55}\n"
            f"  Exceptions  : {self.n_exceptions} / {self.n_observations} days\n"
            f"  Zone        : {color}{self.zone}{RESET}\n"
            f"  k add-on    : {self.k_add:.2f}\n"
            f"  Multiplier  : {self.multiplier:.2f}x\n"
            f"  p-value     : {self.p_value_green:.4f}\n"
            f"{'='*55}"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Core classification function
# ─────────────────────────────────────────────────────────────────────────────

def classify(
    n_exceptions: int,
    n_observations: int = 250,
    confidence_level: float = 0.99,
) -> TrafficLightResult:
    """
    Classify a model into Basel traffic light zone.

    Parameters
    ----------
    n_exceptions : int
        Number of days where realised loss exceeded 99% VaR.
    n_observations : int
        Backtesting window (Basel standard: 250 trading days).
    confidence_level : float
        VaR confidence level (default: 99%).
    """
    alpha = 1 - confidence_level

    if n_exceptions >= RED_THRESHOLD:
        entry = RED_ENTRY
    else:
        entry = BASEL_PENALTY_TABLE[n_exceptions]

    # P(X ≥ n_exc) under Binomial(T, alpha) — one-sided p-value
    p_value = 1 - stats.binom.cdf(n_exceptions - 1, n_observations, alpha)

    # Cumulative distribution for chart
    k_vals = range(16)
    p_cum = {k: round(stats.binom.pmf(k, n_observations, alpha), 6) for k in k_vals}

    return TrafficLightResult(
        n_exceptions=n_exceptions,
        n_observations=n_observations,
        zone=entry["zone"],
        k_add=entry["k_add"],
        multiplier=entry["multiplier"],
        p_value_green=round(p_value, 6),
        p_cumulative=p_cum,
    )


def classify_from_series(
    returns: pd.Series,
    var: pd.Series,
    confidence_level: float = 0.99,
    window: int = 250,
) -> TrafficLightResult:
    """
    Classify using the most recent `window` observations.

    Automatically aligns returns and VaR forecasts, drops NaN,
    and applies classification to the trailing window.
    """
    exceptions = get_exceptions(returns, var)
    recent = exceptions.dropna().tail(window)
    n_exc = int(recent.sum())
    return classify(n_exc, len(recent), confidence_level)


# ─────────────────────────────────────────────────────────────────────────────
# Rolling traffic light over time
# ─────────────────────────────────────────────────────────────────────────────

def rolling_traffic_light(
    returns: pd.Series,
    var: pd.Series,
    confidence_level: float = 0.99,
    window: int = 250,
) -> pd.DataFrame:
    """
    Compute rolling Basel traffic light classification.

    For each date t (with t ≥ window), classify based on exceptions
    in the preceding `window` days.

    Returns
    -------
    pd.DataFrame
        Columns: n_exceptions, zone, multiplier, p_value
    """
    exceptions = get_exceptions(returns, var).dropna()
    results = []

    for i in range(window, len(exceptions) + 1):
        w = exceptions.iloc[i - window:i]
        n_exc = int(w.sum())
        r = classify(n_exc, window, confidence_level)
        results.append({
            "date": exceptions.index[i - 1],
            "n_exceptions": n_exc,
            "zone": r.zone,
            "multiplier": r.multiplier,
            "p_value": r.p_value_green,
        })

    return pd.DataFrame(results).set_index("date")


# ─────────────────────────────────────────────────────────────────────────────
# Capital charge computation
# ─────────────────────────────────────────────────────────────────────────────

def capital_charge(
    var_series: pd.Series,
    traffic_light_df: pd.DataFrame,
    lookback: int = 60,
) -> pd.Series:
    """
    Compute the Basel market risk capital charge.

    Capital = multiplier * average(VaR_{t-1}, ..., VaR_{t-60})

    The multiplier is determined by the current traffic light zone.

    Parameters
    ----------
    var_series : pd.Series
        Daily VaR forecasts (positive convention).
    traffic_light_df : pd.DataFrame
        Output from rolling_traffic_light().
    lookback : int
        Number of days for the VaR average (Basel: 60 trading days).
    """
    # Align multiplier to var series
    mult = traffic_light_df["multiplier"].reindex(var_series.index).ffill()
    avg_var = var_series.rolling(window=lookback, min_periods=1).mean()
    return mult * avg_var


# ─────────────────────────────────────────────────────────────────────────────
# Summary report
# ─────────────────────────────────────────────────────────────────────────────

def traffic_light_report(
    returns: pd.Series,
    var_dict: dict,               # {model_name: VaRResult}
    confidence_level: float = 0.99,
    window: int = 250,
) -> pd.DataFrame:
    """
    Generate a comparative traffic light report across multiple models.

    Parameters
    ----------
    var_dict : dict
        Dictionary mapping model names to VaRResult objects.
    """
    rows = []
    for name, result in var_dict.items():
        exc = get_exceptions(returns, result.var).dropna().tail(window)
        n_exc = int(exc.sum())
        r = classify(n_exc, len(exc), confidence_level)
        rows.append({
            "Model": name,
            "Exceptions": n_exc,
            "Expected": round((1 - confidence_level) * len(exc), 1),
            "Zone": r.zone,
            "Multiplier": r.multiplier,
            "p-value": round(r.p_value_green, 4),
        })

    df = pd.DataFrame(rows).set_index("Model")
    df = df.sort_values("Exceptions")
    return df
