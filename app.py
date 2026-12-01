"""Streamlit app for the FM group project (2270 Financial Modelling, Nova SBE).
The calculations are the notebook's functions in strategy.py.
Run locally: streamlit run app.py
"""
import os

import matplotlib
matplotlib.use('Agg')                       # strategy.py imports pyplot; the server has no display
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

import strategy

REPO_URL = 'https://github.com/jneel77778/FM-2270-BB-Group-Assignment'
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
PORTFOLIOS = ['Strategy', '1/n', '60/40']
MIN_MONTHS = 12                             # 12 so that 2022 alone can be shown
ROLLING = 36                                # same window as the notebook's rolling figures

FX_OPTIONS = {'bonds_hedged': 'Bonds hedged, rest unhedged',
              'unhedged': 'Everything unhedged',
              'hedged': 'Everything hedged'}
REBAL_OPTIONS = {'M': 'Monthly', 'Q': 'Quarterly'}
BOND_OPTIONS = {'TIP': 'TIP (inflation-linked)', 'TLT': 'TLT (long Treasuries)'}
WINDOWS = [12, 24, 36, 48, 60]
DEFENSIVE_DEFAULT = strategy.ASSETS[-1]

# Chart style from the notebook's style cell
PALETTE = strategy.PALETTE
ASSET_COLORS = {**strategy.ASSET_COLORS, 'TLT': strategy.ASSET_COLORS['TIP']}   # TLT takes TIP's place
INK, MUTED, GRID, SHADE = strategy.INK, strategy.MUTED, strategy.GRID, strategy.SHADE
FONT = "Arial, Helvetica, 'Liberation Sans', 'DejaVu Sans', sans-serif"
HOVER_TEXT = {**PALETTE, '1/n': '#2C6CA6'}  # the light 1/n blue is too pale for text
HOVER_BOX = 'rgba(255,255,255,0.85)'
STRESS_YEARS = (2008, 2020, 2022)
year_label = lambda year: f'’{int(year) % 100:02d}'   # two digits so the labels fit on narrow screens
PLOT_CONFIG = {'displayModeBar': False}

ABOUT = '''
**Method** (the notebook's code, unchanged)
- **Rule:** each month every ETF gets a weight proportional to 1 / its volatility, so steadier assets get more weight.
  Universe: SPY (US equities), EFA (international equities), VNQ (US real estate), GLD (gold), IEF (7–10-year
  Treasuries) and TIP (inflation-linked Treasuries; TLT as an alternative).
- **Window:** volatility is the standard deviation of the last 36 monthly EUR returns (12 to 60 selectable). The
  window starts with 12 months and grows to its full length, so the strategy is live from Jan 2006.
- **Timing:** weights are set at the end of a month with data up to that month only and held during the next
  month, so no future information is used.
- **Rebalancing:** back to the target weights every month (or every quarter); in between, weights drift with prices.
- **Costs:** a flat cost in basis points of the amount bought plus sold at each rebalancing, deducted from the
  next month's return. All figures are net of these costs.
- **Currency:** all returns are in EUR. Hedged assets earn their USD return plus the difference between the EUR
  and USD 3-month rates; unhedged assets also carry the USD/EUR exchange-rate move.

**Benchmarks:** *1/n* holds the same six ETFs in equal weights; *60/40* holds 60% SPY and 40% AGG (US investment-grade
bonds). Both use the same currency treatment, rebalancing and costs. Alpha, beta and the information ratio are
measured against 60/40; Sharpe ratios use the EUR 3-month rate (Euribor) as the cash return.

**Data:** monthly, {first} – {last}: ETF adjusted closes (dividends included) and EURUSD from Yahoo Finance, the
3-month Euribor from the ECB and the USD 3-month interbank rate from FRED; interest rates are lagged one month.
The app uses the data snapshot of {snapshot_date}, the same data as the prospectus; *Load latest data* downloads
the series again.

**Thesis check** (all four must hold):
1. volatility below both benchmarks
2. maximum drawdown smaller than both benchmarks
3. Sharpe ratio not more than one standard error below 60/40 (standard error per Lo, 2002)
4. beta against 60/40 below 1

**What the prospectus finds (default settings):** lower volatility and smaller drawdowns than both benchmarks at a
similar risk-adjusted return; no evidence of alpha (t ≈ {t_base}); much smaller losses in 2008, no extra protection
in 2022.

**Main limitations**
- 2022: stocks and bonds fell together, so the large bond weights did not cushion the losses.
- Inverse-volatility weights ignore correlations between the assets; they only look at each asset on its own.
- Volatility is estimated from the past and can change quickly; costs are a flat estimate (no taxes or market impact).
- This is a backtest on one historical period for a university project, not investment advice.
'''


# ---------------------------------------------------------------- data and results (cached)

def load_snapshot():
    """Load the data saved by make_snapshot.py."""
    read = lambda name: pd.read_csv(os.path.join(DATA_DIR, name), index_col=0, parse_dates=True)
    prices_usd = read('prices_usd.csv')
    eurusd = read('eurusd.csv').iloc[:, 0]
    rates = read('rates.csv')
    with open(os.path.join(DATA_DIR, 'snapshot_date.txt')) as f:
        snapshot_date = f.read().strip()
    return (prices_usd, eurusd, rates), snapshot_date


@st.cache_data(show_spinner=False)
def get_snapshot():
    """Return the snapshot data and its date."""
    return load_snapshot()


@st.cache_data(ttl=86400, show_spinner=False)
def get_live_data():
    """Download the data with load_data. Failed downloads are not cached."""
    return strategy.load_data(strategy.START, strategy.END)


def choose_data():
    """Return (data, source, snapshot date), using live data once 'Load latest data' has succeeded."""
    snapshot, snapshot_date = get_snapshot()
    if st.button('Load latest data', width='stretch',
                 help='Download the same series again from Yahoo Finance, ECB and FRED with the notebook\'s '
                      'load_data (up to a minute). The sample period does not change; Yahoo\'s adjusted prices '
                      'can differ very slightly from the snapshot.'):
        with st.spinner('Downloading from Yahoo Finance, ECB and FRED; may take up to a minute'):
            try:
                get_live_data()
                st.session_state['data_source'], st.session_state['live_failed'] = 'live', False
            except Exception:             # network errors, empty Yahoo columns or a failed data check
                st.session_state['data_source'], st.session_state['live_failed'] = 'snapshot', True
    if st.session_state.get('data_source') == 'live':
        st.caption('Using the latest data (live download).')
        return get_live_data(), 'live', snapshot_date
    st.caption(f'Using the data snapshot of {snapshot_date}, the same data as the prospectus.')
    return snapshot, 'snapshot', snapshot_date


@st.cache_data(show_spinner='Running the backtest…')
def get_results(fx_mode, window, rebalance, cost_bps, defensive, data_tag, _data):
    """Run run_all for one set of assumptions. data_tag keys the cache."""
    return strategy.run_all(make_params(fx_mode, window, rebalance, cost_bps, defensive), _data)


def make_params(fx_mode, window, rebalance, cost_bps, defensive):
    """Return the run_all parameters for the sidebar settings."""
    assets = [a for a in strategy.ASSETS if a != DEFENSIVE_DEFAULT] + [defensive]
    return {'assets': assets, 'fx_mode': fx_mode, 'window': window, 'min_periods': None,
            'rebalance': rebalance, 'cost_bps': cost_bps}


# ---------------------------------------------------------------- period slicing

def slice_results(run, start, end):
    """Return the results of the three portfolios for the months start to end."""
    return {name: run['results'][name].loc[start:end] for name in PORTFOLIOS}


def period_metrics(run, start, end):
    """Return net-of-cost metrics for the period, computed with perf_stats on the sliced series."""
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
    """Return the thesis test for these metrics."""
    # object rows: comparison_row stores True/False next to numbers, which pandas 3 warns about in float rows
    s, e, b = (metrics.loc[name].astype(object) for name in PORTFOLIOS)
    return strategy.comparison_row(s, e, b)


# ---------------------------------------------------------------- chart data

def growth_data(res):
    """Return the growth of EUR 1, net of costs."""
    return {name: strategy.cumulative(res[name]['net']) for name in PORTFOLIOS}


def drawdown_data(res):
    """Return the drawdowns from the previous peak, net of costs."""
    drawdowns = {}
    for name in PORTFOLIOS:
        value = strategy.cumulative(res[name]['net'])
        drawdowns[name] = value / value.cummax() - 1
    return pd.DataFrame(drawdowns)


def calendar_data(res):
    """Return net calendar-year returns, labelling partial years with their months."""
    net = pd.DataFrame({name: res[name]['net'] for name in PORTFOLIOS})
    yearly = (1 + net).groupby(net.index.year).prod() - 1
    labels = []
    for year in yearly.index:
        months = net.index[net.index.year == year]
        labels.append(str(year) if len(months) == 12 else f'{year} ({months[0]:%b}–{months[-1]:%b})')
    yearly.index = labels
    return yearly


def weights_data(res, assets):
    """Return the weights the strategy held each month, after drift."""
    held = res['Strategy'][[f'w_{a}' for a in assets]].copy()
    held.columns = assets
    return held


def rolling_data(run, start, end, window=ROLLING):
    """Return rolling volatility and rolling beta against 60/40 for the period, net of costs."""
    # computed on the whole backtest, so the first months of the period also have a full window
    res, rf = run['results'], run['rf']
    vol = pd.DataFrame({name: res[name]['net'].rolling(window).std() * np.sqrt(12) for name in PORTFOLIOS})
    excess = {name: res[name]['net'] - rf for name in PORTFOLIOS}
    beta = pd.DataFrame({name: excess[name].rolling(window).cov(excess['60/40'])
                         / excess['60/40'].rolling(window).var() for name in ['Strategy', '1/n']})
    return vol.loc[start:end], beta.loc[start:end]


def download_csv(res, assets):
    """Return the period's net returns and strategy weights as CSV."""
    out = pd.DataFrame({f'{name} net return': res[name]['net'] for name in PORTFOLIOS})
    held = weights_data(res, assets)
    held.columns = [f'Strategy weight {a}' for a in assets]
    out = out.join(held)
    out.index = out.index.strftime('%Y-%m')
    out.index.name = 'month'
    return out.to_csv()


# ---------------------------------------------------------------- chart style helpers

def style(fig, title, subtitle, height, legend='top', source=strategy.SOURCE, right=24, bottom=40, top=48):
    """Apply the common figure layout."""
    legends = {'top': dict(y=1.02, yanchor='bottom'), 'bottom': dict(y=-0.09, yanchor='top')}
    fig.update_layout(
        meta=dict(title=title, subtitle=subtitle, source=source),   # shown as page text by show(): Plotly titles do not wrap
        height=height, paper_bgcolor='white', plot_bgcolor='white',
        font=dict(family=FONT, size=13, color=INK),
        margin=dict(l=60, r=right, t=top, b=bottom),
        showlegend=legend is not None,
        legend=dict(orientation='h', x=0, xanchor='left', font=dict(size=12), bgcolor='rgba(0,0,0,0)',
                    **legends.get(legend or 'top')),
        hovermode='x', spikedistance=-1,              # default hoverdistance: -1 hides the date on the axis
        hoverlabel=dict(bgcolor=HOVER_BOX, font=dict(family=FONT, size=12), namelength=-1),
    )
    fig.update_xaxes(showgrid=False, showline=True, linecolor='#B0B0B0', ticks='outside', tickcolor='#B0B0B0',
                     ticklen=4, tickfont=dict(color=MUTED), fixedrange=True,
                     showspikes=True, spikemode='across', spikesnap='cursor', spikecolor='#9A9A9A',
                     spikethickness=1, spikedash='dot', hoverformat='%b %Y')
    fig.update_yaxes(showgrid=True, gridcolor=GRID, zeroline=False, showline=False, ticks='',
                     tickfont=dict(color=MUTED), title_font=dict(color=MUTED, size=12), fixedrange=True)
    return fig


def line(name, x, y, fmt, legend_name=None, color=None, dash=None, **kw):
    """Return a portfolio line with its own hover label."""
    color = color or PALETTE[name]
    return go.Scatter(
        x=x, y=y, name=legend_name or name, mode='lines',
        line=dict(color=color, width=2.8 if name == 'Strategy' else 1.8, dash=dash),
        hovertemplate=f'<b>{name}: %{{y:{fmt}}}</b><extra></extra>',
        hoverlabel=dict(bgcolor=HOVER_BOX, bordercolor=color, font=dict(color=HOVER_TEXT.get(name, color))), **kw)


def shade_years(fig, first, last, label=True, row=None, col=None):
    """Add a labelled grey band for each stress year in the chart."""
    for year in STRESS_YEARS:
        a = max(pd.Timestamp(f'{year}-01-01'), first)
        b = min(pd.Timestamp(f'{year}-12-31'), last)
        if (b - a).days < 90:                         # year mostly outside the chart
            continue
        fig.add_vrect(x0=a, x1=b, fillcolor=SHADE, opacity=1, line_width=0, layer='below', row=row, col=col)
        if label:
            fig.add_annotation(x=a + (b - a) / 2, y=1, yref='y domain', yanchor='top', text=year_label(year),
                               showarrow=False, font=dict(size=10, color=MUTED), row=row, col=col)


def headroom(lo, hi, top=0.14, bottom=0.05):
    """Return a y-axis range with space above the data for the stress-year labels."""
    span = (hi - lo) or abs(hi) or 1.0
    return [lo - bottom * span, hi + top * span]


def pct_format(lo, hi):
    """Return a tick format: whole percents for wide ranges, one decimal for narrow ones."""
    return '.0%' if hi - lo >= 0.2 else '.1%'


def end_labels(fig, ends, y_range, fmt='{:.2f}', gap=0.06):
    """Label the last value of each line at its right end, nudged apart."""
    lo, hi = y_range
    placed = []
    for name, (date, value) in sorted(ends.items(), key=lambda kv: kv[1][1]):
        y = value if not placed else max(value, placed[-1] + gap * (hi - lo))
        placed.append(y)
        fig.add_annotation(x=date, y=y, text=f'{name}  {fmt.format(value)}', xanchor='left', xshift=10,
                           showarrow=False, font=dict(size=12, color=INK))
        fig.add_trace(go.Scatter(x=[date], y=[value], mode='markers', marker=dict(size=7, color=PALETTE[name]),
                                 showlegend=False, hoverinfo='skip'))


def show(fig):
    """Show the chart with its title and subtitle above and its source below."""
    meta = fig.layout.meta
    st.markdown(f"**{meta['title']}**  \n:gray[{meta['subtitle']}]")
    st.plotly_chart(fig, width='stretch', theme=None, config=PLOT_CONFIG)
    st.caption(meta['source'])


# ---------------------------------------------------------------- charts

def growth_chart(res, subtitle):
    growth = growth_data(res)
    fig = go.Figure()
    for name in ['60/40', '1/n', 'Strategy']:            # strategy drawn last, on top
        v = growth[name]
        fig.add_trace(line(name, v.index, v.values, '.2f', legendrank=PORTFOLIOS.index(name)))
    first, last = growth['Strategy'].index[0], growth['Strategy'].index[-1]
    lo = min(v.min() for v in growth.values())
    hi = max(v.max() for v in growth.values())
    y_range = headroom(min(lo, 1.0), max(hi, 1.0))
    fig.add_hline(y=1, line=dict(color='#9A9A9A', width=1))
    shade_years(fig, first, last)
    end_labels(fig, {name: (v.index[-1], v.iloc[-1]) for name, v in growth.items()}, y_range)
    style(fig, 'What EUR 1 grew to, net of costs', subtitle, height=400, right=118)
    fig.update_yaxes(range=y_range, title_text='Value of EUR 1', tickformat='.2f')
    fig.update_xaxes(range=[first, last])
    return fig


def drawdown_chart(res):
    dd = drawdown_data(res)
    fig = go.Figure()
    for name in ['60/40', '1/n', 'Strategy']:            # strategy drawn last, on top
        worst = dd[name].idxmin()
        fig.add_trace(line(name, dd.index, dd[name].values, '.2%', legendrank=PORTFOLIOS.index(name),
                           legend_name=f'{name} (worst {dd[name].min():.1%}, {worst:%b %Y})'))
        fig.add_trace(go.Scatter(x=[worst], y=[dd[name].min()], mode='markers', showlegend=False,
                                 hoverinfo='skip', marker=dict(size=8, color=PALETTE[name])))
    lo = dd.min().min()
    y_range = headroom(lo, 0.0)
    shade_years(fig, dd.index[0], dd.index[-1])
    style(fig, 'Fall from the previous peak, net of costs',
          'How far each portfolio was below its highest value so far; dot = worst point', height=380, top=64)
    fig.update_yaxes(range=y_range, tickformat=pct_format(lo, 0))
    fig.update_xaxes(range=[dd.index[0], dd.index[-1]])
    return fig


def calendar_chart(res):
    yearly = calendar_data(res)
    fig = go.Figure()
    for name in ['Strategy', '60/40', '1/n']:
        color = PALETTE[name]
        fig.add_trace(go.Bar(
            x=yearly.index, y=yearly[name], name=name, marker_color=color,
            visible='legendonly' if name == '1/n' else True,
            hovertemplate=f'<b>{name}: %{{y:.1%}}</b><extra></extra>',
            hoverlabel=dict(bgcolor=HOVER_BOX, bordercolor=color, font=dict(color=HOVER_TEXT[name]))))
    labels = list(yearly.index)
    for i, label in enumerate(labels):                   # stress years: grey band behind the bars
        if int(label[:4]) in STRESS_YEARS:
            fig.add_vrect(x0=i - 0.5, x1=i + 0.5, fillcolor=SHADE, opacity=1, line_width=0, layer='below')
            fig.add_annotation(x=i, y=1, xref='x', yref='y domain', yanchor='top', text=year_label(label[:4]),
                               showarrow=False, font=dict(size=10, color=MUTED))
    lo, hi = float(yearly.min().min()), float(yearly.max().max())
    fig.add_hline(y=0, line=dict(color='#9A9A9A', width=1))
    style(fig, 'Net return in each calendar year',
          'Strategy and 60/40; click 1/n in the legend to add it. Grey: stress years 2008, 2020, 2022', height=380,
          right=60, bottom=104)
    fig.update_layout(barmode='group', bargap=0.25, bargroupgap=0.05)
    fig.update_xaxes(type='category', showspikes=False, ticks='', tickangle=-45 if len(labels) > 8 else 0)
    fig.update_yaxes(range=headroom(min(lo, 0), max(hi, 0), top=0.14, bottom=0.08), tickformat=pct_format(lo, hi))
    return fig


def weights_chart(res, assets, subtitle):
    held = weights_data(res, assets)
    first, last = held.index[0], held.index[-1]
    fig = go.Figure()
    for asset in assets:
        fig.add_trace(go.Scatter(
            x=held.index, y=held[asset], name=asset, mode='lines', stackgroup='weights',
            line=dict(width=0.6, color=ASSET_COLORS[asset]), fillcolor=ASSET_COLORS[asset],
            hovertemplate=f'{asset}: %{{y:.1%}}<extra></extra>'))
    for year in STRESS_YEARS:                            # stress years: marker bar and label above the plot
        a, b = max(pd.Timestamp(f'{year}-01-01'), first), min(pd.Timestamp(f'{year}-12-31'), last)
        if (b - a).days < 90:
            continue
        fig.add_shape(type='rect', x0=a, x1=b, y0=1.015, y1=1.03, xref='x', yref='paper',
                      fillcolor=MUTED, line_width=0)
        fig.add_annotation(x=a + (b - a) / 2, y=1.035, yref='paper', yanchor='bottom', text=year_label(year),
                           showarrow=False, font=dict(size=10, color=MUTED))
    last_w = held.iloc[-1]                               # direct labels at the right end, mid-band
    mid = last_w.cumsum() - last_w / 2
    for asset in assets:
        fig.add_annotation(x=last, y=mid[asset], text=f'{asset}  {last_w[asset]:.0%}', xanchor='left', xshift=8,
                           showarrow=False, font=dict(size=12, color=INK))
    style(fig, 'Strategy weights held each month', subtitle, height=420, legend='bottom', right=88, bottom=80,
          top=44, source=strategy.SOURCE + ' Grey bars above the chart: 2008, 2020, 2022.')
    fig.update_layout(hovermode='x unified', legend=dict(traceorder='normal'))
    fig.update_yaxes(range=[0, 1], tickformat='.0%', showgrid=False)
    fig.update_xaxes(range=[first, last])
    return fig


def risk_chart(vol, beta):
    first, last = vol['Strategy'].first_valid_index(), vol.index[-1]
    vol, beta = vol.loc[first:], beta.loc[first:]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.16,
                        subplot_titles=(f'Volatility, % p.a. (previous {ROLLING} months)',
                                        f'Beta against 60/40 (previous {ROLLING} months)'))
    for annotation in fig.layout.annotations:            # panel titles left-aligned
        annotation.update(x=0, xanchor='left', font=dict(size=13, color=INK))
    for name in ['60/40', '1/n', 'Strategy']:
        fig.add_trace(line(name, vol.index, vol[name].values, '.2%', legendgroup=name,
                           legendrank=PORTFOLIOS.index(name)), row=1, col=1)
    for name in ['1/n', 'Strategy']:
        fig.add_trace(line(name, beta.index, beta[name].values, '.2f', legendgroup=name, showlegend=False),
                      row=2, col=1)
    fig.add_hline(y=1, line=dict(color=PALETTE['60/40'], width=1.4, dash='dash'), row=2, col=1,
                  annotation_text='60/40 (beta = 1)', annotation_position='top right',
                  annotation_font=dict(size=11, color=HOVER_TEXT['60/40']))
    shade_years(fig, first, last, row=1, col=1)
    shade_years(fig, first, last, label=False, row=2, col=1)
    style(fig, f'Rolling {ROLLING}-month volatility and beta against 60/40',
          'Monthly returns net of costs; beta on excess returns over the EUR 3-month rate, not annualised',
          height=580, top=84)
    fig.update_layout(legend=dict(y=1.075))              # legend above the first panel's title
    lo_v, hi_v = float(vol.min().min()), float(vol.max().max())
    fig.update_yaxes(row=1, col=1, tickformat=pct_format(lo_v, hi_v), range=headroom(lo_v, hi_v, top=0.16))
    fig.update_yaxes(row=2, col=1, tickformat='.1f', rangemode='tozero',
                     range=[0, max(1.2, float(beta.max().max()) + 0.1)])
    fig.update_xaxes(range=[first, last])
    fig.update_xaxes(showticklabels=False, row=1, col=1)
    return fig


# ---------------------------------------------------------------- tables and formatting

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
    """Return the metrics as text, one row per measure and one column per portfolio."""
    return pd.DataFrame({name: [fmt(metrics.loc[name, col]) for _, col, fmt in TABLE_ROWS]
                         for name in PORTFOLIOS}, index=[label for label, _, _ in TABLE_ROWS])


def thesis_table(metrics, row):
    """Return the four thesis criteria as a table."""
    se, threshold = row['Sharpe std. error'], row['Sharpe 60/40'] - row['Sharpe std. error']
    tests = [
        ('Volatility below both benchmarks',
         [pct(row['volatility (ann.)']), pct(row['vol 1/n']), pct(row['vol 60/40'])], row['lower vol']),
        ('Max drawdown smaller than both',
         [pct(row['max drawdown']), pct(row['max drawdown 1/n']), pct(row['max drawdown 60/40'])],
         row['smaller drawdown']),
        (f'Sharpe not more than 1 SE below 60/40 (at least {num(threshold)}; SE {num(se)}, Lo 2002)',
         [num(row['Sharpe']), num(row['Sharpe 1/n']), num(row['Sharpe 60/40'])], row['Sharpe not worse']),
        ('Beta against 60/40 below 1', [num(metrics.loc[name, 'beta']) for name in PORTFOLIOS], row['beta < 1']),
    ]
    return pd.DataFrame([[label, *values, '✓' if ok else '✗'] for label, values, ok in tests],
                        columns=['Test', 'Strategy', '1/n', '60/40', 'Result'])


def result_colour(value):
    return 'color: #1E7B45; font-weight: 700' if value == '✓' else 'color: #B42318; font-weight: 700'


# ---------------------------------------------------------------- page

def main():
    st.set_page_config(page_title='Inverse-volatility portfolio for a euro family office', layout='wide')

    controls = st.sidebar.container()                 # filled later, but shown above the data section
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
        st.button('Reset to prospectus defaults', on_click=reset, width='stretch',
                  help='Back to the settings of the prospectus: bonds hedged, 36-month window, monthly '
                       'rebalancing, 10 bps trading cost, TIP, full period.')
        fx_mode = st.radio('Currency treatment', list(FX_OPTIONS), format_func=FX_OPTIONS.get, key='fx_mode',
                           help='All ETFs trade in USD. Unhedged: the EUR return includes the USD/EUR exchange-rate '
                                'move. Hedged: the exchange-rate move is removed and the return gains (or loses) the '
                                'difference between the EUR and USD 3-month interest rates. Applies to every portfolio, '
                                'including the benchmarks.')
        window = st.select_slider('Volatility window (months)', WINDOWS, key='window',
                                  help='How many past months of returns are used to estimate each asset\'s volatility. '
                                       'Shorter windows react faster but trade more. The window starts at 12 months '
                                       'and grows to the chosen length, so every setting starts in Jan 2006.')
        rebalance = st.radio('Rebalancing', list(REBAL_OPTIONS), format_func=REBAL_OPTIONS.get,
                             key='rebalance', horizontal=True,
                             help='How often the portfolio is brought back to its target weights. Quarterly: at the '
                                  'end of March, June, September and December; in between, the weights drift with '
                                  'prices. The benchmarks are rebalanced on the same schedule.')
        cost_bps = st.slider('Trading cost (bps per unit traded)', 0, 50, step=5, key='cost_bps',
                             help='Cost of trading, in basis points of the amount bought plus sold (100 bps = 1%). '
                                  'Charged at every rebalancing, for all three portfolios; the first purchase is free.')
        defensive = st.radio('Defensive bond', list(BOND_OPTIONS), format_func=BOND_OPTIONS.get, key='defensive',
                             help='The second bond ETF next to IEF (7–10-year Treasuries): TIP holds inflation-linked '
                                  'Treasuries, TLT holds 20+-year Treasuries, which are more sensitive to interest rates.')
        st.subheader('Period')
        start = st.selectbox('Start', months, key='start', format_func=lambda d: f'{d:%b %Y}',
                             help='First month shown. The backtest always starts in Jan 2006; a later start shows '
                                  'that part of it, as the notebook\'s sub-period rows do.')
        end = st.selectbox('End', months, key='end', format_func=lambda d: f'{d:%b %Y}',
                           help=f'Last month shown (the data end in {last_month:%b %Y}). The period must be at least '
                                f'{MIN_MONTHS} months long.')
        st.caption(f'The strategy is live from {first_month:%b %Y}; a later start shows that part of the '
                   'same backtest, as in the notebook\'s sub-period rows.')

    n_months = (end.year - start.year) * 12 + end.month - start.month + 1
    is_default = all(st.session_state[k] == v for k, v in defaults.items())

    # ---- intro
    st.title('Inverse-volatility portfolio for a euro family office')
    st.markdown(
        'A backtest for a family office that measures its wealth in euros. The portfolio holds six ETFs with '
        'weights proportional to **1 / volatility**, with the bond ETFs hedged into EUR, and is compared with an '
        'equal-weight portfolio (1/n) and a 60/40 stock–bond portfolio. '
        '**The default settings reproduce the prospectus (Table 1)**; change an assumption in the sidebar to test it.')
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
    assets = run['params']['assets']
    period = f'{start:%b %Y} – {end:%b %Y}'
    fx_label = FX_OPTIONS[fx_mode].lower()
    settings = (f'{fx_label}, {window}-month window, {REBAL_OPTIONS[rebalance].lower()} '
                f'rebalancing, {cost_bps} bps per unit traded')

    # ---- key figures
    st.subheader(f'Key figures, {period}')
    s, b = metrics.loc['Strategy'], metrics.loc['60/40']
    pp = lambda x: f'{x * 100:+.2f} pp vs 60/40'
    c1, c2, c3, c4 = st.columns(4)
    c1.metric('Mean return (p.a.)', pct(s['mean return (ann.)']), pp(s['mean return (ann.)'] - b['mean return (ann.)']),
              border=True, help='Average monthly return × 12, in EUR, net of trading costs.')
    c2.metric('Volatility (p.a.)', pct(s['volatility (ann.)']), pp(s['volatility (ann.)'] - b['volatility (ann.)']),
              delta_color='inverse', border=True, help='Lower is better: a negative difference is shown in green.')
    c3.metric('Sharpe ratio', num(s['Sharpe']), f"{s['Sharpe'] - b['Sharpe']:+.2f} vs 60/40", border=True,
              help='Return above the EUR 3-month rate per unit of volatility.')
    c4.metric('Max drawdown', pct(s['max drawdown']), pp(s['max drawdown'] - b['max drawdown']),
              border=True, help='Drawdowns are negative: a positive difference means a smaller loss than 60/40.')
    st.caption(f'Strategy, net of costs; {settings}. Delta = difference to the 60/40 benchmark.')

    # ---- 1. growth of EUR 1
    st.subheader('1 · Growth of EUR 1')
    show(growth_chart(res, f'Strategy vs 1/n and 60/40, {period}; EUR, {fx_label}, {cost_bps} bps per unit traded'))
    st.caption('How to read: each line is the value of EUR 1 invested at the start of the period, after trading '
               'costs. A steeper line means a higher return; deeper dips mean larger temporary losses. '
               'Grey bands mark the stress years 2008, 2020 and 2022 where they fall in the period. '
               'Hover over the chart to see the values for a month.')

    # ---- 2. drawdowns
    st.subheader('2 · Drawdowns')
    show(drawdown_chart(res))
    st.caption('How to read: how far each portfolio was below its highest value so far, after costs. 0% means '
               'a new high; the dot marks the worst point, the maximum drawdown in the table.')

    # ---- 3. calendar-year returns
    st.subheader('3 · Calendar-year returns')
    show(calendar_chart(res))
    st.caption('How to read: the net return of each calendar year (compounded monthly returns, as in the '
               'notebook\'s section 3.13). Years only partly inside the period show their months.')

    # ---- 4. weights
    st.subheader('4 · Weights over time')
    bonds = ', '.join(a for a in assets if a in strategy.BOND_ASSETS)
    hedge = {'bonds_hedged': f'bonds ({bonds}) hedged into EUR', 'unhedged': 'all assets unhedged',
             'hedged': 'all assets hedged into EUR'}[fx_mode]
    show(weights_chart(res, assets, f'Inverse-volatility weights after drift; {hedge}; {window}-month window'))
    st.caption('How to read: the share of each ETF in the strategy every month, including the drift between '
               'rebalancing dates. Assets with lower recent volatility, usually the bond ETFs, get larger shares.')

    # ---- 5. risk over time
    st.subheader('5 · Risk over time')
    vol, beta = rolling_data(run, start, end)
    if vol['Strategy'].notna().any():
        show(risk_chart(vol, beta))
        st.caption(f'How to read: each point uses the previous {ROLLING} months of the backtest (which may start '
                   'before the chosen period). Top: annualised volatility. Bottom: beta against 60/40; below 1 means '
                   'the strategy moved less than 60/40.')
    else:
        st.info(f'Rolling {ROLLING}-month figures start in '
                f'{run["results"]["Strategy"].index[ROLLING - 1]:%b %Y}; choose a period that reaches past it.')

    # ---- 6. metrics table
    st.subheader('6 · Performance, net of costs')
    st.table(metrics_table(metrics))
    st.caption('Alpha, beta and information ratio against 60/40, on monthly excess returns over the EUR 3-month '
               'rate. Beta is not annualised. Turnover counts buys plus sells.')
    if n_months < 36:
        st.caption('**Short period:** Sharpe, alpha and t-stats are statistically unreliable over few months.')

    # ---- 7. thesis check
    st.subheader('7 · Thesis check')
    row = thesis_check(metrics)
    st.table(thesis_table(metrics, row).style.map(result_colour, subset=['Result']), hide_index=True)
    if row['thesis holds']:
        st.success('Thesis holds')
    else:
        st.error('Thesis does not hold in this setting')
    st.caption('The thesis: lower risk than both benchmarks at a similar risk-adjusted return. All four criteria '
               'must hold (notebook, Table 2).')

    # ---- download and about
    st.download_button('Download monthly net returns and weights (CSV)', download_csv(res, assets),
                       file_name=f'inverse_vol_{start:%Y%m}_{end:%Y%m}.csv', mime='text/csv',
                       help='Net returns of Strategy, 1/n and 60/40 and the strategy\'s weights held each month, '
                            'for the chosen period and settings (decimals: 0.01 = 1%).')
    base = period_metrics(get_results(strategy.FX_MODE, strategy.WINDOW, strategy.REBAL, strategy.COST_BPS,
                                      DEFENSIVE_DEFAULT, data_tag, data), first_month, last_month)
    with st.expander('About this app'):
        st.markdown(ABOUT.format(snapshot_date=snapshot_date, first=f'{first_month:%b %Y}', last=f'{last_month:%b %Y}',
                                 t_base=num(base.loc['Strategy', 'alpha t-stat'], 1)))

    # ---- footer
    st.divider()
    data_note = ('Data: latest download (via "Load latest data").' if source == 'live'
                 else f'Data: snapshot of {snapshot_date}, the same data as the prospectus.')
    st.caption(
        f'All figures net of trading costs, in EUR, from monthly data. {data_note} '
        f'Sources: Yahoo Finance (ETF prices, EURUSD), ECB (Euribor 3M), FRED (USD 3M interbank rate). '
        f'Source code: [GitHub repository]({REPO_URL}).  \n'
        'Backtest for a university project; not investment advice.')


if __name__ == '__main__':
    main()
