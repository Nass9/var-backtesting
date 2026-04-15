# var-backtesting

> Basel-compliant VaR and Expected Shortfall backtesting framework — 8 estimation models, 7 statistical tests, rolling traffic light classification.

## Overview

This package provides a comprehensive toolkit for Value-at-Risk (VaR) and Expected Shortfall (ES) model validation. It implements the statistical tests used by risk management teams and regulators to assess whether a VaR model is correctly specified — covering both the frequency of exceptions (does the model breach too often?) and their independence (do breaches cluster?).

Built to mirror the backtesting workflow used in regulatory model validation: estimate VaR → count exceptions → apply statistical tests → classify under Basel traffic light.

## Scope

**VaR estimation models:**
| Model | Description | Reference |
|---|---|---|
| Historical Simulation (HS) | Rolling empirical quantile | — |
| Parametric (Normal / Student-t) | Distributional assumption | — |
| EWMA (RiskMetrics) | Exponentially-weighted volatility | RiskMetrics (1996) |
| GARCH(1,1)-t | Conditional volatility + fat tails | Bollerslev (1986) |
| Filtered Historical Simulation (FHS) | GARCH filtering + HS on residuals | McNeil & Frey (2000) |
| EVT / Peaks-over-Threshold | GPD tail fitting | Embrechts et al. (1997) |
| CAViaR (symmetric / asymmetric) | Quantile regression, no distributional assumption | Engle & Manganelli (2004) |
| Cornish-Fisher | Moment-matching for skewed/leptokurtic P&L | Cornish & Fisher (1937) |

**VaR backtesting tests:**
| Test | H0 | Distribution |
|---|---|---|
| Kupiec POF | Correct exception rate | χ²(1) |
| Christoffersen Independence | Exceptions are independent | χ²(1) |
| Christoffersen Conditional Coverage | Correct rate + independence | χ²(2) |
| Dynamic Quantile (DQ) | Hit sequence uncorrelated with past hits and VaR | χ²(k+2) |

**ES backtesting tests:**
| Test | Approach |
|---|---|
| Acerbi & Szekely Z1 | Exception-day loss / ES ratio |
| Acerbi & Szekely Z2 | All-day loss / ES ratio (more powerful) |
| McNeil & Frey Bootstrap | Bootstrap on standardised residuals |

**Basel traffic light:**
- Rolling 250-day exception count → Green / Amber / Red zone
- Capital multiplier (3.00 to 4.00) from BCBS penalty table
- Capital charge: multiplier × 60-day average VaR

## Quick Start

```bash
git clone https://github.com/Nass9/var-backtesting
cd var-backtesting
pip install -r requirements.txt
```

```python
from backtesting import (
    generate_garch_returns,
    run_all_models,
    run_backtest_suite,
    traffic_light_report,
    rolling_traffic_light,
)

# Generate synthetic GARCH(1,1) returns
returns = generate_garch_returns(n=1000, seed=42)

# Estimate VaR with all models
models = run_all_models(returns, confidence_level=0.99, window=250)

# Run full backtest suite on Historical Simulation
suite = run_backtest_suite(returns, models["HS"])
print(suite.summary())

# Basel traffic light across all models
print(traffic_light_report(returns, models))
```

## Example Output

```
                          Statistic  p-value  Reject H0  Exceptions
Test
Kupiec POF                   1.2341   0.2668      False           3
Christoffersen Independence   0.4521   0.5013      False           3
Christoffersen CC             1.6862   0.4303      False           3
Dynamic Quantile (DQ)         3.1240   0.5363      False           3
Acerbi-Szekely Z1             0.0821   0.4120      False           3
Acerbi-Szekely Z2             0.0341   0.3870      False           3
McNeil-Frey Bootstrap ES      0.0023   0.4780      False           3

                   Exceptions  Expected   Zone  Multiplier  p-value
Model
HS                        3.0       2.5  Green        3.00   0.7832
EWMA                      4.0       2.5  Green        3.00   0.5420
Parametric-N              2.0       2.5  Green        3.00   0.9012
Cornish-Fisher            3.0       2.5  Green        3.00   0.7832
EVT/POT                   2.0       2.5  Green        3.00   0.9012
Parametric-t              2.0       2.5  Green        3.00   0.9012
```

## Repository Structure

```
var-backtesting/
├── backtesting/
│   ├── __init__.py
│   ├── var_models.py          # VaR and ES estimation
│   ├── backtesting_tests.py   # Statistical backtesting tests
│   ├── traffic_light.py       # Basel traffic light + capital charge
│   └── utils.py               # Data generation and plotting
├── notebooks/                 # Jupyter notebooks (see below)
├── tests/                     # Pytest unit tests
├── requirements.txt
└── README.md
```

## Notebooks

| Notebook | Content |
|---|---|
| `01_var_estimation.ipynb` | Compare all VaR models on normal, fat-tailed, and GARCH returns |
| `02_backtesting_tests.ipynb` | Run all statistical tests, interpret results |
| `03_traffic_light.ipynb` | Rolling traffic light, capital charge, stress scenario |

## Key Design Choices

**Why CAViaR?** Standard VaR models impose a distributional assumption. CAViaR (Engle & Manganelli, 2004) estimates VaR directly as a quantile regression — no distribution required, and the asymmetric specification captures the leverage effect (negative returns raise future VaR more than equivalent gains).

**Why FHS over plain HS?** Historical Simulation assumes volatility is constant over the lookback window. Filtered HS (McNeil & Frey, 2000) first fits a GARCH model to extract the time-varying volatility, then applies HS to the standardised residuals — combining the benefits of both approaches.

**Why EVT for extreme quantiles?** At 99.9%+ confidence levels, HS has too few tail observations to estimate the quantile reliably. EVT/POT fits a Generalised Pareto Distribution to the empirical tail, providing a principled extrapolation beyond observed data.

**Why test ES separately?** Under Basel III/FRTB, Expected Shortfall has replaced VaR as the primary regulatory risk measure. Standard VaR tests (Kupiec, Christoffersen) do not test ES adequacy. The Acerbi & Szekely (2014) and McNeil & Frey (2000) tests specifically target ES.

## References

- Basel Committee on Banking Supervision (1996). *Supervisory framework for the use of backtesting.*
- Kupiec, P. (1995). Techniques for verifying the accuracy of risk measurement models. *Journal of Derivatives.*
- Christoffersen, P. (1998). Evaluating interval forecasts. *International Economic Review.*
- Engle, R.F. & Manganelli, S. (2004). CAViaR. *JBES.*
- McNeil, A.J. & Frey, R. (2000). Estimation of tail-related risk measures. *Journal of Empirical Finance.*
- Acerbi, C. & Szekely, B. (2014). Back-testing Expected Shortfall. *Risk Magazine.*

## Author

Nassim Sassi · [LinkedIn](https://www.linkedin.com/in/nassim-sassi-554178178/)
