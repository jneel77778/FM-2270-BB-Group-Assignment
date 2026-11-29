"""Consistency of the app with the notebook fm_project_JN.ipynb.

Uses the data snapshot in data/ (no network). Run from the repository folder:  pytest
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import app        # noqa: E402  (importing app does not start the page: main() runs only under streamlit)
import strategy   # noqa: E402

PCT_TOL = 0.05 / 100 + 1e-12     # ±0.05 percentage points (values are decimals)
RATIO_TOL = 0.005 + 1e-12        # ±0.005 for ratios
PCT_COLS = ['mean return (ann.)', 'volatility (ann.)', 'alpha (ann.)', 'max drawdown', 'avg annual turnover']

# Expected values: the saved output of fm_project_JN.ipynb (version of 29 Nov 2026), section 3.7 Table 1,
# net-of-cost rows, Jan 2006 – Oct 2026, as printed there (rounded to 2 decimals; % values in %).
TABLE1_NET = {
    #             mean    vol   Sharpe  alpha  t-stat  beta    IR     max DD  turnover
    'Strategy': (5.83,   6.27,  0.73,   0.94,  1.03,   0.54,  -0.37,  -13.23, 31.85),
    '1/n':      (7.20,   8.28,  0.72,   0.60,  0.60,   0.80,  -0.16,  -22.30, 27.87),
    '60/40':    (7.97,   8.75,  0.76,   0.00,  np.nan, 1.00,  np.nan, -27.56, 18.65),
}
TABLE1_COLS = ['mean return (ann.)', 'volatility (ann.)', 'Sharpe', 'alpha (ann.)', 'alpha t-stat', 'beta',
               'information ratio', 'max drawdown', 'avg annual turnover']

# Same source, section 3.14 Table 2 (strategy, net): the rows the app's controls can reproduce.
#   label: (app settings, (mean %, vol %, Sharpe, beta, max DD %, turnover %), thesis holds)
BASE = dict(fx_mode='bonds_hedged', window=36, rebalance='M', cost_bps=10, defensive='TIP')
TABLE2 = {
    'Base case':                     ({},                       (5.83, 6.27, 0.73, 0.54, -13.23, 31.85), True),
    'Window 12 months':              ({'window': 12},           (5.66, 6.32, 0.70, 0.55, -13.46, 68.16), True),
    'Window 24 months':              ({'window': 24},           (5.79, 6.28, 0.72, 0.54, -13.52, 39.45), True),
    'Window 60 (expanding from 12)': ({'window': 60},           (5.75, 6.24, 0.72, 0.54, -13.25, 26.46), True),
    'Quarterly rebalancing':         ({'rebalance': 'Q'},       (5.92, 6.28, 0.74, 0.54, -13.38, 20.46), True),
    'FX: everything unhedged':       ({'fx_mode': 'unhedged'},  (7.16, 8.06, 0.73, 0.71, -12.37, 33.34), True),
    'FX: everything hedged':         ({'fx_mode': 'hedged'},    (5.26, 7.33, 0.55, 0.62, -18.42, 31.83), True),
    'Universe: TLT instead of TIP':  ({'defensive': 'TLT'},     (6.72, 7.30, 0.75, 0.60, -16.04, 34.10), True),
    'Costs 0 bps':                   ({'cost_bps': 0},          (5.86, 6.27, 0.74, 0.54, -13.21, 31.85), True),
    'Costs 25 bps':                  ({'cost_bps': 25},         (5.79, 6.27, 0.72, 0.54, -13.25, 31.85), True),
    'Costs 50 bps':                  ({'cost_bps': 50},         (5.71, 6.27, 0.71, 0.54, -13.30, 31.85), True),
}
TABLE2_COLS = ['mean return (ann.)', 'volatility (ann.)', 'Sharpe', 'beta', 'max drawdown', 'avg annual turnover']
# 'Only 2022' row: the base-case backtest, metrics on Jan–Dec 2022 only
ONLY_2022 = ((-12.78, 10.48, -1.23, 0.66, -13.23, 32.48),
             {'lower vol': True, 'smaller drawdown': False, 'Sharpe not worse': True, 'beta < 1': True})


@pytest.fixture(scope='module')
def data():
    data, snapshot_date = app.load_snapshot()
    return data


@pytest.fixture(scope='module')
def full_period(data):
    months = data[0].loc[strategy.LIVE_START:].index
    return months[0], months[-1]


_runs = {}


def run_app(data, **changes):
    """run_all for the app's sidebar settings (as get_results; memoised here instead of the Streamlit cache)."""
    settings = {**BASE, **changes}
    key = tuple(sorted(settings.items()))
    if key not in _runs:
        _runs[key] = strategy.run_all(app.make_params(**settings), data)
    return _runs[key]


def assert_close(actual, expected_shown, col, where):
    """expected_shown is a printed notebook value: in % for PCT_COLS, as is for ratios."""
    if pd.isna(expected_shown):
        assert pd.isna(actual), f'{where}: {col}'
    elif col in PCT_COLS:
        assert actual == pytest.approx(expected_shown / 100, abs=PCT_TOL), f'{where}: {col}'
    else:
        assert actual == pytest.approx(expected_shown, abs=RATIO_TOL), f'{where}: {col}'


def test_app_metrics_equal_run_all_exactly(data, full_period):
    """Default settings, full sample: the app's numbers are run_all's own table, exactly."""
    reference = strategy.run_all(strategy.DEFAULTS, data)['table']
    run = run_app(data)                                         # the sidebar defaults ...
    assert run['params'] == {**strategy.DEFAULTS, 'assets': run['params']['assets']}
    assert run['params']['assets'] == strategy.ASSETS           # ... are exactly DEFAULTS
    metrics = app.period_metrics(run, *full_period)
    for name in app.PORTFOLIOS:
        expected = reference.loc[(name, 'net'), metrics.columns].astype(float)
        actual = metrics.loc[name].astype(float)
        pd.testing.assert_series_equal(actual, expected, check_names=False, rtol=0, atol=0)


def test_full_sample_matches_notebook_table1(data, full_period):
    metrics = app.period_metrics(run_app(data), *full_period)
    for name, values in TABLE1_NET.items():
        for col, expected in zip(TABLE1_COLS, values):
            assert_close(metrics.loc[name, col], expected, col, name)


@pytest.mark.parametrize('label', list(TABLE2))
def test_controls_match_notebook_table2(data, full_period, label):
    changes, values, holds = TABLE2[label]
    metrics = app.period_metrics(run_app(data, **changes), *full_period)
    for col, expected in zip(TABLE2_COLS, values):
        assert_close(metrics.loc['Strategy', col], expected, col, label)
    assert bool(app.thesis_check(metrics)['thesis holds']) == holds


def test_only_2022_matches_notebook_table2(data):
    metrics = app.period_metrics(run_app(data), pd.Timestamp('2022-01-01'), pd.Timestamp('2022-12-01'))
    values, tests = ONLY_2022
    for col, expected in zip(TABLE2_COLS, values):
        assert_close(metrics.loc['Strategy', col], expected, col, 'Only 2022')
    row = app.thesis_check(metrics)
    assert {t: bool(row[t]) for t in tests} == tests
    assert not row['thesis holds']


def test_snapshot_has_notebook_sample(data):
    prices_usd, eurusd, rates = data
    assert list(prices_usd.columns) == strategy.ALL_TICKERS
    assert prices_usd.index[0] == pd.Timestamp(strategy.START)
    assert prices_usd.index[-1] == pd.Timestamp(strategy.END) - pd.DateOffset(months=1)
    assert prices_usd.notna().all().all() and eurusd.notna().all() and rates.notna().all().all()


def test_chart_data_equal_notebook_figure_functions(data, full_period):
    """Default settings, full sample: the data behind the app's Plotly charts are exactly the numbers the
    notebook's figure functions plot (they return them). Calendar years: the notebook's section 3.13 code."""
    import matplotlib.pyplot as plt
    strategy.SHOW_FIGURES = False
    run = run_app(data)
    full = app.slice_results(run, *full_period)
    try:
        nb_growth = strategy.plot_growth(run['results'])
        nb_drawdowns = strategy.plot_drawdowns(run['results'])
        nb_weights = strategy.plot_weights(run['results'], strategy.ASSETS)
        nb_vol, _ = strategy.plot_rolling_risk(run['results'], run['rf'], window=36)
        nb_beta = strategy.plot_rolling_beta(run['results'], run['rf'], window=36)
    finally:
        plt.close('all')
    growth = app.growth_data(full)
    for name in app.PORTFOLIOS:
        pd.testing.assert_series_equal(growth[name], nb_growth[name])
    pd.testing.assert_frame_equal(app.drawdown_data(full), nb_drawdowns)
    pd.testing.assert_frame_equal(app.weights_data(full, strategy.ASSETS), nb_weights)
    vol, beta = app.rolling_data(run, *full_period)
    pd.testing.assert_frame_equal(vol, nb_vol)
    pd.testing.assert_frame_equal(beta, nb_beta)
    # notebook section 3.13, verbatim
    res = run['results']
    net = pd.DataFrame({name: res[name]['net'] for name in ['Strategy', '1/n', '60/40']})
    yearly_net = (1 + net).groupby(net.index.year).prod() - 1
    yearly_net.index = [str(y) if y < 2026 else '2026 (Jan-Oct)' for y in yearly_net.index]
    ours = app.calendar_data(full)
    assert list(ours.index[:-1]) == list(yearly_net.index[:-1]) and ours.index[-1] == '2026 (Jan–Oct)'
    np.testing.assert_array_equal(ours.values, yearly_net.values)
