"""
var-backtesting
===============
Basel-compliant VaR backtesting framework.

Modules
-------
var_models        : VaR estimation (HS, Parametric, EWMA, GARCH-t, FHS, EVT, CAViaR, CF)
backtesting_tests : Statistical tests (Kupiec, Christoffersen, DQ, Acerbi-Szekely, McNeil-Frey)
traffic_light     : Basel II/III traffic light classification and capital charge
utils             : Data generation and plotting helpers
"""

from .var_models import (
    VaRResult,
    historical_simulation,
    parametric_var,
    ewma_var,
    garch_t_var,
    filtered_historical_simulation,
    evt_pot_var,
    caviar_var,
    cornish_fisher_var,
    run_all_models,
)

from .backtesting_tests import (
    TestResult,
    BacktestSuite,
    get_exceptions,
    kupiec_pof,
    christoffersen_cc,
    dynamic_quantile,
    acerbi_szekely_z1,
    acerbi_szekely_z2,
    mcneil_frey_es_test,
    run_backtest_suite,
)

from .traffic_light import (
    TrafficLightResult,
    classify,
    classify_from_series,
    rolling_traffic_light,
    capital_charge,
    traffic_light_report,
    BASEL_PENALTY_TABLE,
)

from .utils import (
    generate_normal_returns,
    generate_t_returns,
    generate_garch_returns,
    generate_stress_scenario,
    plot_var_comparison,
    plot_exceptions,
    plot_traffic_light,
    plot_backtest_summary,
)

__version__ = "1.0.0"
__author__ = "Nassim Sassi"
