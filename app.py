"""Streamlit app for the FM group project (2270 Financial Modelling, Nova SBE).

The calculations are the notebook's own functions (strategy.py, copied verbatim from fm_project_JN.ipynb).
The app adds no finance logic: it calls run_all for the chosen settings, slices the results to the chosen
period and recomputes perf_stats on that slice, exactly as the notebook's Table 2 sub-period rows do.

Run locally:  streamlit run app.py
"""
import os
import threading

import matplotlib
matplotlib.use('Agg')                       # draw off-screen; the app shows the figures with st.pyplot
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
import streamlit as st

import strategy

strategy.SHOW_FIGURES = False               # never call plt.show() inside the app
# plot_weights looks up a colour per asset; the notebook's palette has none for TLT (only tested in Table 2).
# TLT takes TIP's colour because it takes TIP's place in the universe.
strategy.ASSET_COLORS.setdefault('TLT', strategy.ASSET_COLORS['TIP'])

REPO_URL = 'https://github.com/jneel77778/FM-2270-BB-Group-Assignment'
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
PORTFOLIOS = ['Strategy', '1/n', '60/40']
MIN_MONTHS = 12                             # shortest period allowed (12 so that 2022 alone can be shown)

FX_OPTIONS = {'bonds_hedged': 'Bonds hedged, rest unhedged',
              'unhedged': 'Everything unhedged',
              'hedged': 'Everything hedged'}
REBAL_OPTIONS = {'M': 'Monthly', 'Q': 'Quarterly'}
BOND_OPTIONS = {'TIP': 'TIP (inflation-linked)', 'TLT': 'TLT (long Treasuries)'}
WINDOWS = [12, 24, 36, 48, 60]
DEFENSIVE_DEFAULT = strategy.ASSETS[-1]     # 'TIP'

_plot_lock = threading.Lock()               # pyplot keeps global state: draw one figure at a time


# ---------------------------------------------------------------- data and results (cached)

def load_snapshot():
    """The data saved by make_snapshot.py, in the same form load_data returns."""
    read = lambda name: pd.read_csv(os.path.join(DATA_DIR, name), index_col=0, parse_dates=True)
    prices_usd = read('prices_usd.csv')
    eurusd = read('eurusd.csv').iloc[:, 0]
    rates = read('rates.csv')
    with open(os.path.join(DATA_DIR, 'snapshot_date.txt')) as f:
        snapshot_date = f.read().strip()
    return (prices_usd, eurusd, rates), snapshot_date


@st.cache_data(show_spinner=False)
def get_snapshot():
    """The committed snapshot: the app's default data (instant, the same data as the prospectus)."""
    return load_snapshot()


@st.cache_data(ttl=86400, show_spinner=False)
def get_live_data():
    """Live data via the notebook's load_data. Only successful downloads are cached: if it fails,
    the exception reaches the caller, which stays on the snapshot."""
    return strategy.load_data(strategy.START, strategy.END)


def choose_data():
    """The snapshot by default; live data once 'Load latest data' has succeeded in this session.
    Returns (data, source, snapshot date)."""
    snapshot, snapshot_date = get_snapshot()
    if st.button('Load latest data', width='stretch',
                 help='Download the data again from Yahoo Finance, ECB and FRED with the notebook\'s load_data.'):
        with st.spinner('Downloading from Yahoo Finance, ECB and FRED; may take up to a minute'):
            try:
                get_live_data()
                st.session_state['data_source'], st.session_state['live_failed'] = 'live', False
            except Exception:             # any failure: network, empty Yahoo columns, a failed check
                st.session_state['data_source'], st.session_state['live_failed'] = 'snapshot', True
    if st.session_state.get('data_source') == 'live':
        st.caption('Using the latest data (live download).')
        return get_live_data(), 'live', snapshot_date
    st.caption(f'Using the data snapshot of {snapshot_date}, the same data as the prospectus.')
    return snapshot, 'snapshot', snapshot_date


@st.cache_data(show_spinner='Running the backtest…')
def get_results(fx_mode, window, rebalance, cost_bps, defensive, data_tag, _data):
    """run_all for one set of assumptions. The live start is always the notebook's (Jan 2006);
    the chosen period is a slice of these results (see period_metrics)."""
    return strategy.run_all(make_params(fx_mode, window, rebalance, cost_bps, defensive), _data)


def make_params(fx_mode, window, rebalance, cost_bps, defensive):
    """The run_all parameters for the sidebar settings (everything else stays at DEFAULTS)."""
    assets = [a for a in strategy.ASSETS if a != DEFENSIVE_DEFAULT] + [defensive]
    return {'assets': assets, 'fx_mode': fx_mode, 'window': window, 'min_periods': None,
            'rebalance': rebalance, 'cost_bps': cost_bps}


# ---------------------------------------------------------------- period slicing (as Table 2's sub-periods)

def slice_results(run, start, end):
    """The run_all results for Strategy, 1/n and 60/40, cut to the months start..end."""
    return {name: run['results'][name].loc[start:end] for name in PORTFOLIOS}


def period_metrics(run, start, end):
    """Net-of-cost metrics for the period, computed with perf_stats on the sliced series, as in the
    notebook's Table 2 sub-periods (alpha, beta, IR vs 60/40; Sharpe std. error per Lo (2002)).
    For the full sample this equals run_all's own table."""
    res = slice_results(run, start, end)
    rf = run['rf'].loc[start:end]
    bench = res['60/40']['net']
    rows = {}
    for name in PORTFOLIOS:
        stats = strategy.perf_stats(res[name]['net'], bench, rf, res[name]['turnover'])
        stats['Sharpe std. error'] = np.sqrt((1 + stats['Sharpe'] ** 2 / 2) / (len(rf) / 12))   # Lo (2002)
        rows[name] = stats
    return pd.DataFrame(rows).T


def thesis_check(metrics):
    """The notebook's Table 2 thesis test (strategy.comparison_row) for these metrics.
    The rows are passed as object dtype because comparison_row stores True/False next to the numbers;
    with float rows pandas 3 warns about that (the values are the same either way)."""
    s, e, b = (metrics.loc[name].astype(object) for name in PORTFOLIOS)
    return strategy.comparison_row(s, e, b)


# ---------------------------------------------------------------- formatting

def pct(x, digits=2):
    if pd.isna(x):
        return '–'
    return f'{0.0 if abs(x * 100) < 0.5 * 10 ** -digits else x * 100:.{digits}f}%'   # no '-0.00%'


def num(x, digits=2):
    if pd.isna(x):
        return '–'
    return f'{0.0 if abs(x) < 0.5 * 10 ** -digits else x:.{digits}f}'   # no '-0.00'


TABLE_ROWS = [('Mean return (% p.a.)', 'mean return (ann.)', pct),
              ('Volatility (% p.a.)', 'volatility (ann.)', pct),
              ('Sharpe ratio', 'Sharpe', num),
              ('Alpha vs 60/40 (% p.a.)', 'alpha (ann.)', pct),
              ('Alpha t-stat', 'alpha t-stat', num),
              ('Beta vs 60/40', 'beta', num),
              ('Information ratio vs 60/40', 'information ratio', num),
              ('Max drawdown', 'max drawdown', pct),
              ('Turnover (% p.a.)', 'avg annual turnover', pct)]


def metrics_table(metrics):
    """The metrics as formatted text: one row per measure, one column per portfolio."""
    return pd.DataFrame({name: [fmt(metrics.loc[name, col]) for _, col, fmt in TABLE_ROWS]
                         for name in PORTFOLIOS}, index=[label for label, _, _ in TABLE_ROWS])


def fit_to_period(fig, n_months):
    """Layout fixes for periods shorter than the notebook's 2006-2026 (presentation only, no numbers change).
    The notebook's figure functions assume the full sample: stress-year markers are drawn even outside the
    axis, end labels sit 4 months right of the last date, and ticks are every 2 years. For the full sample
    nothing here applies, so the default view shows the notebook's figures unchanged."""
    for ax in fig.axes:
        x0, x1 = ax.get_xlim()
        to_num = lambda x: np.atleast_1d(ax.xaxis.convert_units(x)).astype(float)
        for line in list(ax.lines):                   # markers entirely outside the period (e.g. 2008 bar)
            raw = np.asarray(line.get_xdata())
            if raw.size == 0 or np.issubdtype(raw.dtype, np.number):
                continue                              # not dates (e.g. axhline: x in axes coordinates)
            xs = to_num(raw)
            if xs.max() < x0 or xs.min() > x1:
                line.remove()
            elif not line.get_clip_on() and (xs.min() < x0 or xs.max() > x1):
                line.set_xdata(np.clip(xs, x0, x1))  # marker partly outside: stop it at the axis edge
        right = x1 + 0.02 * (x1 - x0)                 # end labels: just right of the plot
        for text in list(ax.texts):
            x = to_num(text.get_position()[0])[0]
            if x < x0 or (x > x1 and text.get_ha() == 'center'):
                text.remove()                         # stress-year label outside the period
            elif x > right:
                text.set_x(right)
        if n_months <= 36:                            # short period: quarterly month ticks
            ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 4, 7, 10)))
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
            if isinstance(ax.yaxis.get_major_formatter(), PercentFormatter):
                ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=None))   # no '-3%' for -2.5%


def clear_baseline(fig, n_months):
    """Growth chart, periods under 36 months: the stress-year labels sit at the top of the plot, which is
    where the 1.00 line runs when the portfolios mostly lost money. Hide them if they would sit on that
    line, and always for 24 months or less (the shaded band then covers most of the chart anyway)."""
    if n_months >= 36:
        return                                        # full sample and long periods: unchanged
    for ax in fig.axes:
        y0, y1 = ax.get_ylim()
        baseline = (1 - y0) / (y1 - y0)               # height of the 1.00 line, as a share of the axis
        near_line = baseline > 0.88                   # the label occupies roughly the top 12% (va='top' at 0.98)
        for text in list(ax.texts):
            if text.get_text().isdigit() and text.get_ha() == 'center' and (n_months <= 24 or near_line):
                text.remove()


def draw(plot_function, *args, n_months, subtitle=None):
    """Draw a notebook figure function into the page; optionally replace its subtitle with one that
    states the current settings (the notebook's subtitles describe the base case)."""
    with _plot_lock:
        plot_function(*args)
        fig = plt.gcf()
        if subtitle is not None:
            fig.texts[1].set_text(subtitle)          # new_figure: texts[0] = title, texts[1] = subtitle
        fit_to_period(fig, n_months)
        if plot_function is strategy.plot_growth:
            clear_baseline(fig, n_months)
        st.pyplot(fig)
        plt.close('all')


# ---------------------------------------------------------------- page

def main():
    st.set_page_config(page_title='Inverse-volatility portfolio for a euro family office', layout='wide')

    controls = st.sidebar.container()                 # assumptions first, data section below them
    with st.sidebar:
        st.subheader('Data')
        data, source, snapshot_date = choose_data()
    prices_usd = data[0]
    months = list(prices_usd.loc[strategy.LIVE_START:].index)        # months the strategy can earn a return
    first_month, last_month = months[0], months[-1]

    defaults = {'fx_mode': strategy.FX_MODE, 'window': strategy.WINDOW, 'rebalance': strategy.REBAL,
                'cost_bps': strategy.COST_BPS, 'defensive': DEFENSIVE_DEFAULT,
                'start': first_month, 'end': last_month}
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)

    def reset():
        for k, v in defaults.items():
            st.session_state[k] = v

    # ---- sidebar
    with controls:
        st.header('Assumptions')
        st.button('Reset to prospectus defaults', on_click=reset, width='stretch')
        fx_mode = st.radio('Currency treatment', list(FX_OPTIONS), format_func=FX_OPTIONS.get, key='fx_mode',
                           help='Hedged returns earn the USD return plus the EUR–USD rate difference.')
        window = st.select_slider('Volatility window (months)', WINDOWS, key='window',
                                  help='Window for each asset\'s volatility; it expands from 12 months '
                                       'until it reaches this length, then rolls.')
        rebalance = st.radio('Rebalancing', list(REBAL_OPTIONS), format_func=REBAL_OPTIONS.get,
                             key='rebalance', horizontal=True)
        cost_bps = st.slider('Trading cost (bps per unit traded)', 0, 50, step=5, key='cost_bps')
        defensive = st.radio('Defensive bond', list(BOND_OPTIONS), format_func=BOND_OPTIONS.get, key='defensive')
        st.subheader('Period')
        start = st.selectbox('Start', months, key='start', format_func=lambda d: f'{d:%b %Y}')
        end = st.selectbox('End', months, key='end', format_func=lambda d: f'{d:%b %Y}')
        st.caption(f'The strategy is live from {first_month:%b %Y}; a later start shows that part of the '
                   'same backtest, as in the notebook\'s sub-period rows.')

    n_months = (end.year - start.year) * 12 + end.month - start.month + 1
    is_default = all(st.session_state[k] == v for k, v in defaults.items())

    # ---- header
    st.title('Inverse-volatility portfolio for a euro family office')
    st.markdown(
        'The strategy holds six ETFs (US and international equities, real estate, gold and two US bond funds) '
        'with weights proportional to **1 / volatility**, rebalanced monthly; returns are in **EUR**, with the '
        'bond ETFs hedged against the dollar. It is compared with an equal-weight portfolio (1/n) and a 60/40 '
        'stock–bond portfolio. **The default settings reproduce the prospectus (Table 1).** '
        'Change an assumption in the sidebar to see how performance and the benchmark comparison respond.')
    if st.session_state.get('live_failed'):
        st.warning(f'Live download failed; showing data snapshot from {snapshot_date}.')
    if is_default:
        st.caption('Showing the prospectus defaults.')

    if n_months < MIN_MONTHS:
        st.warning(f'Choose a period of at least {MIN_MONTHS} months (end on or after start); '
                   f'the current choice has {max(n_months, 0)}.')
        st.stop()

    data_tag = f'{source}:{snapshot_date}'
    run = get_results(fx_mode, window, rebalance, cost_bps, defensive, data_tag, data)
    metrics = period_metrics(run, start, end)
    res = slice_results(run, start, end)
    period = f'{start:%b %Y} – {end:%b %Y}'
    settings = (f'{FX_OPTIONS[fx_mode].lower()}, {window}-month window, {REBAL_OPTIONS[rebalance].lower()} '
                f'rebalancing, {cost_bps} bps per unit traded')

    # ---- 1. key figures
    st.subheader(f'Key figures, {period}')
    s, b = metrics.loc['Strategy'], metrics.loc['60/40']
    pp = lambda x: f'{x * 100:+.2f} pp vs 60/40'
    c1, c2, c3, c4 = st.columns(4)
    c1.metric('Mean return (p.a.)', pct(s['mean return (ann.)']), pp(s['mean return (ann.)'] - b['mean return (ann.)']))
    c2.metric('Volatility (p.a.)', pct(s['volatility (ann.)']), pp(s['volatility (ann.)'] - b['volatility (ann.)']),
              delta_color='inverse', help='Lower is better: a negative difference is shown in green.')
    c3.metric('Sharpe ratio', num(s['Sharpe']), f"{s['Sharpe'] - b['Sharpe']:+.2f} vs 60/40")
    c4.metric('Max drawdown', pct(s['max drawdown']), pp(s['max drawdown'] - b['max drawdown']),
              help='Drawdowns are negative: a positive difference means a smaller loss than 60/40.')
    st.caption(f'Strategy, net of costs; {settings}. Delta = difference to the 60/40 benchmark.')

    # ---- 2. growth of EUR 1
    draw(strategy.plot_growth, res, n_months=n_months,
         subtitle=f'Strategy vs 1/n and 60/40, {period}; EUR, {FX_OPTIONS[fx_mode].lower()}, '
                  f'{cost_bps} bps per unit traded')

    # ---- 3. metrics table and 4. thesis check, side by side
    left, right = st.columns([3, 2], gap='large')
    with left:
        st.subheader('Performance, net of costs')
        st.table(metrics_table(metrics))
        st.caption('Alpha, beta and information ratio against 60/40, on monthly excess returns over the EUR '
                   '3-month rate. Beta is not annualised. Turnover counts buys plus sells.')
        if n_months < 36:
            st.caption('**Short period:** Sharpe, alpha and t-stats are statistically unreliable over few months.')

    with right:
        st.subheader('Thesis check')
        row = thesis_check(metrics)
        mark = lambda ok: '✓' if ok else '✗'
        checks = [
            (row['lower vol'], 'Volatility below both benchmarks',
             f"{pct(row['volatility (ann.)'])} vs 1/n {pct(row['vol 1/n'])}, 60/40 {pct(row['vol 60/40'])}"),
            (row['smaller drawdown'], 'Max drawdown smaller than both',
             f"{pct(row['max drawdown'])} vs 1/n {pct(row['max drawdown 1/n'])}, "
             f"60/40 {pct(row['max drawdown 60/40'])}"),
            (row['Sharpe not worse'], 'Sharpe not more than 1 SE below 60/40',
             f"{num(row['Sharpe'])} vs 60/40 {num(row['Sharpe 60/40'])}; threshold "
             f"{num(row['Sharpe 60/40'] - row['Sharpe std. error'])} (SE {num(row['Sharpe std. error'])}, Lo 2002)"),
            (row['beta < 1'], 'Beta below 1', f"beta vs 60/40 = {num(row['beta'])}"),
        ]
        for ok, label, detail in checks:
            st.markdown(f'**{mark(ok)} {label}**  \n{detail}')
        if row['thesis holds']:
            st.success('Thesis holds')
        else:
            st.error('Thesis does not hold in this setting')

    # ---- 5. drawdowns and weights
    tab_dd, tab_w = st.tabs(['Drawdowns', 'Weights'])
    with tab_dd:
        draw(strategy.plot_drawdowns, res, n_months=n_months)
    with tab_w:
        assets = run['params']['assets']
        bonds = ', '.join(a for a in assets if a in strategy.BOND_ASSETS)
        hedge = {'bonds_hedged': f'bonds ({bonds}) hedged into EUR', 'unhedged': 'all assets unhedged',
                 'hedged': 'all assets hedged into EUR'}[fx_mode]
        draw(strategy.plot_weights, res, assets, n_months=n_months,
             subtitle=f'Inverse-volatility weights after drift; {hedge}; {window}-month window')

    # ---- 6. footer
    st.divider()
    data_note = ('Data: latest download (via "Load latest data").' if source == 'live'
                 else f'Data: snapshot of {snapshot_date}, the same data as the prospectus.')
    st.caption(
        f'All figures net of trading costs, in EUR, from monthly data. {data_note} '
        f'Sources: Yahoo Finance (ETF prices, EURUSD), ECB (Euribor 3M), FRED (USD 3M interbank rate). '
        f'Source code and notebook: [GitHub repository]({REPO_URL}).  \n'
        'Backtest for a university project; not investment advice.')


if __name__ == '__main__':
    main()
