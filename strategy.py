# strategy.py: copied from the notebook fm_project_JN.ipynb (version of 29 Nov 2026).
# The code below is the notebook's code, cell by cell, unchanged except for the changes listed in
# app-build-spec.md section 2: display() -> print(), SHOW_FIGURES switch in finish(), this header.
# Do not edit the strategy here: change the notebook and copy again.


# ---- notebook cell 5 ------------------------------------------------------------
# [parameters] Imports and settings
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf

# --- Sample and universe ---
START, END   = '2004-12-01', '2026-11-01'       
ASSETS       = ['SPY', 'EFA', 'VNQ', 'GLD', 'IEF', 'TIP']   # design C; TLT tested in Table 2
BOND_ASSETS  = ['IEF', 'TIP', 'TLT', 'AGG']     # hedged under 'bonds_hedged'
BENCH_6040   = {'SPY': 0.6, 'AGG': 0.4}
ALL_TICKERS  = ['SPY', 'EFA', 'VNQ', 'GLD', 'IEF', 'TIP', 'TLT', 'AGG']   # one batched download
FX_TICKER    = 'EURUSD=X'                       # USD per 1 EUR

# --- Strategy settings ---
FX_MODE      = 'bonds_hedged'                   # decided base case | 'unhedged' | 'hedged'
WINDOW       = 36                               # volatility window in months
MIN_PERIODS  = min(12, WINDOW)                  # window expands from 12 to 36, then rolls
REBAL        = 'M'                              # 'M' monthly | 'Q' quarterly (Mar/Jun/Sep/Dec)
COST_BPS     = 10                               # per unit traded (buys + sells)
LIVE_START   = '2006-01-01'                     # first month the strategy earns a return


# ---- notebook cell 7 ------------------------------------------------------------
# [style] Chart style: colours, fonts and layout helpers used by every figure
import matplotlib.dates as mdates
from matplotlib.ticker import PercentFormatter, FuncFormatter

# Colours (checked for colour-blind readers): one per portfolio, one per asset, plus greys for text and grid
PALETTE = {'Strategy': '#1D4F91', '1/n': '#5B9BD5', '60/40': '#A8781E'}
ASSET_COLORS = {'SPY': '#1D4F91', 'EFA': '#6CA6DE', 'VNQ': '#8A5FA8',
                'GLD': '#C08A2B', 'IEF': '#2E7D52', 'TIP': '#6DC28C'}
INK, MUTED, GRID, SHADE = '#1F1F1F', '#6B6B6B', '#E4E4E4', '#F0F0F0'
SOURCE = 'Source: Yahoo Finance, ECB, FRED; group calculations.'
SHOW_FIGURES = True         # False: the app draws the figures without plt.show()
SAVE_FIGURES = False        # True: also save every figure as a 300-dpi PNG in a 'figures' folder (for the prospectus)

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans'],
    'font.size': 9.5, 'axes.titlesize': 10, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
    'axes.titlecolor': INK, 'axes.titlepad': 8, 'axes.labelcolor': MUTED, 'axes.labelsize': 9,
    'axes.edgecolor': '#B0B0B0', 'axes.linewidth': 0.8,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.spines.left': False,
    'axes.grid': True, 'axes.grid.axis': 'y', 'grid.color': GRID, 'grid.linewidth': 0.8,
    'xtick.color': MUTED, 'ytick.color': MUTED, 'xtick.major.size': 3, 'ytick.major.size': 0,
    'legend.frameon': False, 'legend.fontsize': 9, 'lines.linewidth': 1.6,
    'figure.dpi': 110, 'savefig.dpi': 300, 'savefig.bbox': 'tight', 'figure.facecolor': 'white'})


def new_figure(title, subtitle, nrows=1, ncols=1, height=4.2, width=10,
               right=0.97, bottom=0.62, hspace=0.35, wspace=0.25, **kw):
    """Figure with a left-aligned title and subtitle, and room above the plot for a legend."""
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, height), **kw)
    head = 1.1                                            # inches above the plots: title, subtitle, legend
    fig.subplots_adjust(left=0.08, right=right, top=1 - head / height, bottom=bottom / height,
                        hspace=hspace, wspace=wspace)
    fig.text(0.08, 1 - 0.15 / height, title, fontsize=12.5, fontweight='bold', color=INK, va='top')
    fig.text(0.08, 1 - 0.45 / height, subtitle, fontsize=9.5, color=MUTED, va='top')
    return fig, axes


def top_legend(ax, ncol=3, **kw):
    """Legend in one row above the plot, never on top of the data."""
    ax.legend(loc='lower left', bbox_to_anchor=(0, 1.02), ncol=ncol, borderaxespad=0,
              handlelength=1.8, columnspacing=1.8, **kw)


def add_source(fig, text=SOURCE):
    fig.text(0.08, 0.1 / fig.get_figheight(), text, fontsize=8, color=MUTED, va='bottom')


def date_axis(ax, step=2):
    """Year ticks every `step` years, no axis label."""
    ax.xaxis.set_major_locator(mdates.YearLocator(step))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    ax.set_xlabel('')


def shade_years(ax, years=(2008, 2020, 2022), label=True):
    """Light grey band for the stress years, labelled at the top inside the plot.
    Call it after set_xlim: only the visible part of each year is shaded and labelled."""
    x0, x1 = [pd.Timestamp(mdates.num2date(x)).tz_localize(None) for x in ax.get_xlim()]
    for yr in years:
        a, b = max(pd.Timestamp(f'{yr}-01-01'), x0), min(pd.Timestamp(f'{yr}-12-31'), x1)
        if (b - a).days < 90:                              # year (almost) outside the chart: skip
            continue
        ax.axvspan(a, b, color=SHADE, lw=0, zorder=0)
        if label:
            ax.text(a + (b - a) / 2, 0.98, str(yr), transform=ax.get_xaxis_transform(),
                    ha='center', va='top', fontsize=8, color=MUTED)


def end_labels(ax, ends, fmt='{:.2f}', gap=0.06):
    """Label the last value of each line at its right end, nudged apart so labels never overlap.
    ends = {name: (date, value)}; gap = minimum distance as a share of the y-axis range."""
    lo, hi = ax.get_ylim()
    min_gap = gap * (hi - lo)
    placed = []
    for name, (date, value) in sorted(ends.items(), key=lambda kv: kv[1][1]):
        y = value if not placed else max(value, placed[-1] + min_gap)
        placed.append(y)
        ax.text(date + pd.DateOffset(months=4), y, f'{name}  {fmt.format(value)}',
                fontsize=8.5, color=INK, va='center', ha='left', clip_on=False)
        ax.plot([date], [value], 'o', ms=4, color=PALETTE.get(name, INK), clip_on=False, zorder=5)


def finish(fig, name):
    """Show the figure; with SAVE_FIGURES = True also save it as figures/<name>.png (300 dpi)."""
    if SAVE_FIGURES:
        import os
        os.makedirs('figures', exist_ok=True)
        fig.savefig(f'figures/{name}.png')
    if SHOW_FIGURES:
        plt.show()


# ---- notebook cell 8 ------------------------------------------------------------
# [functions] Figures: every chart in the notebook is drawn here, so the results sections stay short.
# Each function draws one figure, shows it, and returns the numbers it plotted.

def plot_data_check(prices_usd, eurusd, rates):
    """Data check (section 2.5): one panel per ETF, then EURUSD and the two rates."""
    fig, axes = new_figure('Data check: ETF prices in USD',
                           f'Rebased to 1 at {prices_usd.index[0]:%b %Y}, log scale; monthly adjusted closes',
                           nrows=2, ncols=4, height=4.6, sharex=True, sharey=True, hspace=0.45, wspace=0.12)
    rebased = prices_usd / prices_usd.iloc[0]
    for ax, ticker in zip(axes.flat, rebased.columns):
        ax.plot(rebased.index, rebased[ticker], color=PALETTE['Strategy'], lw=1.3)
        ax.set_yscale('log')
        ax.set_yticks([0.5, 1, 2, 5, 10])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f'{y:g}'))
        ax.yaxis.set_minor_locator(plt.NullLocator())
        ax.set_title(ticker)
        date_axis(ax, step=8)
    add_source(fig, 'Source: Yahoo Finance.')
    finish(fig, 'data_check_prices')

    fig, axes = new_figure('Data check: exchange rate and interest rates',
                           'EURUSD (USD per 1 EUR; rising = weaker USD) and 3-month rates in % p.a., lagged one month',
                           ncols=2, height=3.8, wspace=0.18)
    axes[0].plot(eurusd.index, eurusd, color=PALETTE['Strategy'], lw=1.4)
    axes[0].set_title('EURUSD', pad=22)
    axes[1].plot(rates.index, rates['eur_3m'] * 1200, color=PALETTE['Strategy'], lw=1.6, label='EUR 3M (Euribor)')
    axes[1].plot(rates.index, rates['usd_3m'] * 1200, color=PALETTE['60/40'], lw=1.6, label='USD 3M (interbank)')
    axes[1].axhline(0, color='#9A9A9A', lw=0.8)
    axes[1].set_title('3-month interest rates, % p.a.', pad=22)
    axes[1].legend(loc='lower left', bbox_to_anchor=(0, 1.0), ncol=2, borderaxespad=0)
    for ax in axes:
        date_axis(ax, step=4)
    add_source(fig, 'Source: Yahoo Finance, ECB, FRED.')
    finish(fig, 'data_check_fx_rates')


def plot_growth(res):
    """Figure 1: growth of 1 EUR, net of costs. Returns {name: cumulative value series}."""
    start, end = res['Strategy'].index[0], res['Strategy'].index[-1]
    fig, ax = new_figure('Figure 1: Growth of EUR 1, net of costs',
                         f'Strategy vs 1/n and 60/40, {start:%b %Y} – {end:%b %Y}; EUR, bonds hedged, '
                         f'{COST_BPS} bps per unit traded', right=0.86)
    growth = {name: cumulative(res[name]['net']) for name in ['Strategy', '1/n', '60/40']}
    for name, value in growth.items():
        ax.plot(value.index, value, color=PALETTE[name], lw=2.4 if name == 'Strategy' else 1.6, label=name)
    ax.axhline(1, color='#9A9A9A', lw=0.8)
    ax.set_xlim(value.index[0], value.index[-1])
    shade_years(ax)
    ax.set_ylabel('Value of EUR 1')
    date_axis(ax)
    end_labels(ax, {name: (v.index[-1], v.iloc[-1]) for name, v in growth.items()})
    top_legend(ax)
    add_source(fig)
    finish(fig, 'figure1_growth')
    return growth


def plot_weights(res, assets):
    """Figure 2: the weights the strategy held each month (after drift). Returns them as a DataFrame."""
    held = res['Strategy'][[f'w_{a}' for a in assets]]
    held.columns = assets
    fig, ax = new_figure('Figure 2: Strategy weights held each month',
                         'Inverse-volatility weights after drift; bonds (IEF, TIP) hedged into EUR',
                         height=4.6, right=0.9, bottom=0.95)
    ax.stackplot(held.index, held.T.values, labels=assets,
                 colors=[ASSET_COLORS[a] for a in assets], edgecolor='white', linewidth=0.4)
    for yr in [2008, 2020, 2022]:                     # stress years: marker bar + label above the plot
        a, b = pd.Timestamp(f'{yr}-01-01'), pd.Timestamp(f'{yr}-12-31')
        ax.plot([a, b], [1.02, 1.02], transform=ax.get_xaxis_transform(), color=MUTED, lw=3,
                solid_capstyle='butt', clip_on=False)
        ax.text(a + (b - a) / 2, 1.05, str(yr), transform=ax.get_xaxis_transform(),
                ha='center', va='bottom', fontsize=8, color=MUTED)
    ax.set_ylim(0, 1)
    ax.set_xlim(held.index[0], held.index[-1])
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.grid(False)
    date_axis(ax)
    last = held.iloc[-1]                              # direct labels at the right end, mid-band
    mid = last.cumsum() - last / 2
    for asset in assets:
        ax.text(held.index[-1] + pd.DateOffset(months=4), mid[asset], f'{asset}  {last[asset]:.0%}',
                va='center', fontsize=8.5, color=INK, clip_on=False)
    ax.legend(loc='upper left', bbox_to_anchor=(0, -0.14), ncol=len(assets), borderaxespad=0)
    add_source(fig, SOURCE + ' Grey bars above the chart: 2008, 2020, 2022.')
    finish(fig, 'figure2_weights')
    return held


def plot_drawdowns(res):
    """Figure 3: % below the previous peak, net. Returns the drawdowns as a DataFrame."""
    fig, ax = new_figure('Figure 3: Drawdown from the previous peak, net of costs',
                         'How far each portfolio was below its highest value so far; dot = worst point')
    drawdowns = {}
    for name in ['60/40', '1/n', 'Strategy']:        # strategy drawn last, on top
        value = cumulative(res[name]['net'])
        dd = value / value.cummax() - 1
        drawdowns[name] = dd
        worst = dd.idxmin()
        ax.plot(dd.index, dd, color=PALETTE[name], lw=2.4 if name == 'Strategy' else 1.6,
                label=f'{name} (worst {dd.min():.1%}, {worst:%b %Y})')
        ax.plot([worst], [dd.min()], 'o', ms=5, color=PALETTE[name], zorder=5)
    ax.set_xlim(dd.index[0], dd.index[-1])
    ax.set_ylim(top=0.045)                           # headroom: year labels sit above the 0% lines
    shade_years(ax)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    date_axis(ax)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], loc='lower left', bbox_to_anchor=(0, 1.02), ncol=3, borderaxespad=0)
    add_source(fig)
    finish(fig, 'figure3_drawdowns')
    return pd.DataFrame(drawdowns)[['Strategy', '1/n', '60/40']]


def plot_rolling_beta(res, rf, window=36):
    """Figure 4: rolling beta against 60/40 on monthly excess returns, net. Returns the betas."""
    excess = {name: res[name]['net'] - rf for name in ['Strategy', '1/n', '60/40']}
    betas = pd.DataFrame({name: excess[name].rolling(window).cov(excess['60/40'])
                                / excess['60/40'].rolling(window).var() for name in ['Strategy', '1/n']})
    fig, ax = new_figure(f'Figure 4: Rolling {window}-month beta against 60/40',
                         'Monthly excess returns over the EUR 3M rate, net of costs; beta is not annualised')
    for name in ['1/n', 'Strategy']:
        ax.plot(betas.index, betas[name], color=PALETTE[name], lw=2.4 if name == 'Strategy' else 1.6, label=name)
    ax.axhline(1, color=PALETTE['60/40'], lw=1.2, ls='--', label='60/40 (beta = 1)')
    ax.set_xlim(betas.dropna().index[0], betas.index[-1])
    ax.set_ylim(0, max(1.2, betas.max().max() + 0.1))
    shade_years(ax)
    date_axis(ax)
    handles, labels = ax.get_legend_handles_labels()
    order = [labels.index('Strategy'), labels.index('1/n'), labels.index('60/40 (beta = 1)')]
    ax.legend([handles[i] for i in order], [labels[i] for i in order],
              loc='lower left', bbox_to_anchor=(0, 1.02), ncol=3, borderaxespad=0)
    add_source(fig)
    finish(fig, 'figure4_rolling_beta')
    return betas


def plot_measures(table1, period):
    """Figure 5: the Table 1 measures (net of costs), one small bar chart per measure."""
    names = ['Strategy', '1/n', '60/40']
    # (column in Table 1, panel title, factor: 100 turns 0.058 into 5.8 %, number format)
    measures = [('mean return (ann.)', 'Mean return, % p.a.', 100, '{:.1f}'),
                ('volatility (ann.)', 'Volatility, % p.a.', 100, '{:.1f}'),
                ('Sharpe', 'Sharpe ratio', 1, '{:.2f}'),
                ('alpha (ann.)', 'Alpha vs 60/40, % p.a.', 100, '{:.2f}'),
                ('beta', 'Beta vs 60/40 (not annualised)', 1, '{:.2f}'),
                ('information ratio', 'Information ratio vs 60/40', 1, '{:.2f}')]
    fig, axes = new_figure('Figure 5: Performance measures, net of costs',
                           f'{period}; alpha, beta and information ratio measured against 60/40',
                           nrows=2, ncols=3, height=5.6, hspace=0.55, wspace=0.18)
    for ax, (column, title, factor, fmt) in zip(axes.flat, measures):
        values = [table1.loc[(name, 'net'), column] * factor for name in names]
        values = [0.0 if pd.notna(v) and abs(v) < 5e-4 else v for v in values]   # no '-0.00'
        valid = [v for v in values if pd.notna(v)]
        ax.bar(names, [0 if pd.isna(v) else v for v in values], width=0.6, color=[PALETTE[n] for n in names])
        ax.axhline(0, color='#9A9A9A', lw=0.8)
        ax.set_title(title)
        ax.set_yticks([])                              # the value labels carry the numbers
        ax.grid(False)
        ax.spines['bottom'].set_visible(False)
        ax.tick_params(axis='x', length=0)
        span = max(abs(v) for v in valid)
        ax.set_ylim(min(0, min(valid)) - 0.18 * span, max(0, max(valid)) + 0.18 * span)
        for j, v in enumerate(values):                 # value label just outside the end of each bar
            if pd.isna(v):
                ax.text(j, 0, 'n/a', ha='center', va='bottom', fontsize=8.5, color=MUTED)
                continue
            ax.annotate(fmt.format(v), xy=(j, v), xytext=(0, 3 if v >= 0 else -3), textcoords='offset points',
                        ha='center', va='bottom' if v >= 0 else 'top', fontsize=9, color=INK)
    add_source(fig)
    finish(fig, 'figure5_measures')


def plot_rolling_risk(res, rf, window=36):
    """Figure 6: rolling volatility and Sharpe ratio, net. Returns (volatility, sharpe) DataFrames."""
    vol, sharpe = {}, {}
    for name in ['60/40', '1/n', 'Strategy']:
        r_net = res[name]['net']
        r_excess = r_net - rf
        vol[name] = r_net.rolling(window).std() * np.sqrt(12)
        sharpe[name] = (r_excess.rolling(window).mean() * 12
                        / (r_excess.rolling(window).std() * np.sqrt(12)))
    fig, axes = new_figure(f'Figure 6: Rolling {window}-month volatility and Sharpe ratio, net of costs',
                           f'Each point uses the previous {window} months; Sharpe over the EUR 3M rate',
                           nrows=2, height=6.4, sharex=True, hspace=0.3)
    for name in ['60/40', '1/n', 'Strategy']:
        lw = 2.4 if name == 'Strategy' else 1.6
        axes[0].plot(vol[name].index, vol[name], color=PALETTE[name], lw=lw, label=name)
        axes[1].plot(sharpe[name].index, sharpe[name], color=PALETTE[name], lw=lw, label=name)
    axes[0].set_ylabel('Volatility, % p.a.')
    axes[0].yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    axes[1].set_ylabel('Sharpe ratio')
    axes[1].axhline(0, color='#9A9A9A', lw=0.8)
    axes[1].set_xlim(vol['Strategy'].dropna().index[0], vol['Strategy'].index[-1])
    for ax in axes:
        shade_years(ax)
    date_axis(axes[1])
    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].legend(handles[::-1], labels[::-1], loc='lower left', bbox_to_anchor=(0, 1.02), ncol=3, borderaxespad=0)
    add_source(fig)
    finish(fig, 'figure6_rolling_risk')
    cols = ['Strategy', '1/n', '60/40']
    return pd.DataFrame(vol)[cols], pd.DataFrame(sharpe)[cols]


# ---- notebook cell 10 ------------------------------------------------------------
# [functions] 1.2 inverse_vol_weights

def inverse_vol_weights(returns, window=WINDOW, min_periods=MIN_PERIODS):
    """Target weights set at the end of month t, using only returns up to and including t."""
    # annualised volatility of each asset over the last `window` months (at least `min_periods`)
    vol = returns.rolling(window, min_periods=min_periods).std() * np.sqrt(12)

    # weight = (1 / vol) divided by the sum of (1 / vol) over all assets
    inv_vol = 1 / vol
    weights = inv_vol.div(inv_vol.sum(axis=1), axis=0)

    # keep only months where EVERY asset has a volatility estimate
    return weights[vol.notna().all(axis=1)]


# ---- notebook cell 12 ------------------------------------------------------------
# [functions] 1.3 backtest

def fixed_weights(weights, dates):
    """The same target weights every month (e.g. {'SPY': 0.6, 'AGG': 0.4}) as a DataFrame."""
    return pd.DataFrame([weights] * len(dates), index=dates)


def backtest(returns, target_weights, rebalance=REBAL, cost_bps=COST_BPS, start=LIVE_START):
    """Monthly backtest with drift, rebalancing and trading costs.
    Target weights dated t are bought at the end of month t and held during month t+1.
    Returns one row per live month: gross, net, turnover, cost and the weights held."""
    assert rebalance in ('M', 'Q'), rebalance
    r = returns[target_weights.columns]
    first = pd.Timestamp(start) - pd.DateOffset(months=1)      # initial purchase: end of this month
    rows = []
    held = None
    for t in r.loc[first:].index:
        # 1) During month t: earn the return on the weights held, then let them drift
        if held is not None:
            gross = (held * r.loc[t]).sum()
            drifted = held * (1 + r.loc[t]) / (1 + gross)
            # `traded` is still the trade made at the END OF LAST MONTH: it is paid now
            rows.append({'date': t, 'gross': gross, 'turnover': traded,
                         **held.add_prefix('w_').to_dict()})

        # 2) At the end of month t: buy the first portfolio, rebalance, or keep the drifted weights
        if held is None:
            held, traded = target_weights.loc[t], np.nan          # initial purchase: not counted
        elif rebalance == 'M' or t.month in (3, 6, 9, 12):
            traded = (target_weights.loc[t] - drifted).abs().sum()   # buys + sells
            held = target_weights.loc[t]
        else:
            held, traded = drifted, 0.0

    out = pd.DataFrame(rows).set_index('date')
    # 3) Costs: the trade at the end of month t-1 is paid out of month t's return
    out['cost'] = out['turnover'].fillna(0) * cost_bps / 10_000
    out['net'] = out['gross'] - out['cost']
    weight_cols = [c for c in out.columns if c.startswith('w_')]
    return out[['gross', 'net', 'turnover', 'cost'] + weight_cols]


# ---- notebook cell 15 ------------------------------------------------------------
# [functions] 2.1 Retry helper

def with_retry(download, tries=3,  wait=15):
    """Run download(); if it fails, wait and try again, up to `tries` times."""
    for attempt in range(tries):
        try:
            return download()
        except Exception as err:
            if attempt == tries - 1:          # last attempt failed: stop and show the error
                raise
            print(f'Download failed ({err}); trying again in {wait} seconds')
            time.sleep(wait)


def yahoo_close(tickers, start, end):
    """Monthly adjusted closes from Yahoo. yfinance does not raise an error when a download fails
    (it returns empty columns), so we raise one ourselves; that is what lets with_retry try again."""
    df = yf.download(tickers, start=start, end=end, interval='1mo',
                     auto_adjust=True, progress=False)['Close']
    if df.empty:
        raise ValueError('Yahoo returned no data at all')
    empty = list(df.columns[df.isna().all()])
    if empty:
        raise ValueError(f'Yahoo returned no data for {empty}')
    return df


# ---- notebook cell 17 ------------------------------------------------------------
# [functions] 2.2 Interest-rate readers

def read_fred(series_id):
    """One FRED series in % p.a., indexed by month."""
    url = f'https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}'
    df = pd.read_csv(url, index_col=0, parse_dates=True)
    return pd.to_numeric(df.iloc[:, 0], errors='coerce')      # blank values become NaN


def read_ecb(series_key):
    """One ECB monthly series in % p.a., indexed by month."""
    url = ('https://data-api.ecb.europa.eu/service/data/FM/'
           f'M.U2.EUR.RT.MM.{series_key}.HSTA?format=csvdata')
    df = pd.read_csv(url)
    dates = pd.to_datetime(df['TIME_PERIOD'])                   # '2026-10' -> 2026-10-01
    return pd.Series(df['OBS_VALUE'].values, index=dates).sort_index()


# ---- notebook cell 19 ------------------------------------------------------------
# [functions] 2.3 fill_gaps

def fill_gaps(rate, name, start=START, end=END, max_gap=3):
    """Fill blank months inside a rate series with the last known value (no look-ahead)."""
    rate = rate.asfreq('MS')                          # one row per month; a missing month becomes a blank
    filled = rate.ffill(limit_area='inside')          # last known value; never extends a series past its end

    # go through the sample months (plus one month before, because rates are lagged) and report every fill
    first = pd.Timestamp(start) - pd.DateOffset(months=1)
    months = rate.index[(rate.index >= first) & (rate.index < pd.Timestamp(end))]
    gap = 0                                           # blank months in a row so far
    for month in months:
        if pd.isna(rate[month]):
            gap = gap + 1
            assert gap <= max_gap, (f'{name}: more than {max_gap} blank months in a row (up to {month:%b %Y}); '
                                    'too long to fill, check the source')
            if pd.notna(filled[month]):
                print(f'{name}: {month:%b %Y} is blank in the source -> filled with the last known value, {filled[month]:.3f}%')
        else:
            gap = 0
    return filled


# ---- notebook cell 21 ------------------------------------------------------------
# [functions] 2.4 load_data

def load_data(start=START, end=END):
    """Download prices, EURUSD and rates, check them, return them on one monthly index."""
    # 1) Prices: one Yahoo download for all ETFs plus EURUSD
    tickers = ALL_TICKERS + [FX_TICKER]
    prices = with_retry(lambda: yahoo_close(tickers, start, end))
    prices.index = prices.index.tz_localize(None)      # drop the time zone so dates match

    # 2) Rates in % p.a.; fill blank months inside the sample (section 2.3)
    eur = fill_gaps(with_retry(lambda: read_ecb('EURIBOR3MD_')), 'Euro rate (ECB)', start, end)
    usd = fill_gaps(with_retry(lambda: read_fred('IR3TIB01USM156N')), 'US rate (FRED)', start, end)

    # 3) % p.a. -> monthly decimal, lag one month, keep only the sample months
    rates = pd.DataFrame({'eur_3m': eur, 'usd_3m': usd}) / 100 / 12
    rates = rates.shift(1).reindex(prices.index)       # month t uses the rate of month t-1

    # 4) Checks: print the verification table and stop on anything suspicious
    data = pd.concat([prices, rates], axis=1)
    table = pd.DataFrame({'first date': data.apply(lambda col: col.first_valid_index()),
                          'last date':  data.apply(lambda col: col.last_valid_index()),
                          'n obs':      data.count(),
                          'missing':    data.isna().sum()})
    print(table)
    assert table['missing'].sum() == 0, 'missing values (see table): not filling them silently'
    assert prices.index[-1] == pd.Timestamp(end) - pd.DateOffset(months=1), 'last month missing'
    assert prices[FX_TICKER].between(0.9, 1.7).all(), 'EURUSD out of range: check quote direction'
    assert (rates.abs() < 0.01).all().all(), 'monthly rate above 1%: check the /100/12 step'

    return prices[ALL_TICKERS], prices[FX_TICKER], rates


# ---- notebook cell 26 ------------------------------------------------------------
# [functions] 2.6 to_eur_returns

def to_eur_returns(prices_usd, eurusd, rf_eur, rf_usd, fx_mode=FX_MODE, bond_assets=BOND_ASSETS):
    """Monthly simple returns in EUR. Each asset is unhedged or hedged depending on fx_mode."""
    assert fx_mode in ('bonds_hedged', 'unhedged', 'hedged'), fx_mode
    r_usd = prices_usd.pct_change()                      # simple monthly return in USD

    # Unhedged: the USD return plus the currency move. eurusd.shift(1) / eurusd > 1 when
    # the USD gained against the EUR (fewer USD per EUR at the end of the month).
    unhedged = (1 + r_usd).mul(eurusd.shift(1) / eurusd, axis=0) - 1

    # Hedged: the USD return plus the rate difference earned (or paid) by the currency hedge
    hedged = r_usd.add(rf_eur - rf_usd, axis=0)

    # Pick hedged or unhedged per asset
    returns = unhedged.copy()
    for asset in returns.columns:
        if fx_mode == 'hedged' or (fx_mode == 'bonds_hedged' and asset in bond_assets):
            returns[asset] = hedged[asset]

    return returns.iloc[1:]                              # the first month has no return


# ---- notebook cell 38 ------------------------------------------------------------
# [functions] 3.2 perf_stats

def perf_stats(r, bench, rf, turnover=None):
    """Performance of monthly returns r against a benchmark, using the risk-free rate rf.
    All three are monthly Series on the same dates. Results are decimals (0.05 = 5%)."""
    bench, rf = bench.reindex(r.index), rf.reindex(r.index)
    assert r.notna().all() and bench.notna().all() and rf.notna().all(), 'inputs must cover the same months'
    excess = r - rf                        # return above the risk-free rate
    bench_excess = bench - rf
    active = r - bench                     # return above the benchmark

    # Beta and alpha from the excess returns (CAPM-style regression on the benchmark)
    beta = excess.cov(bench_excess) / bench_excess.var()            # monthly, NOT annualised
    alpha_m = excess.mean() - beta * bench_excess.mean()             # monthly alpha
    alpha = alpha_m * 12                                             # annualised

    # Is alpha different from zero? t-statistic of the regression intercept (OLS formula)
    n = len(excess)
    resid = excess - alpha_m - beta * bench_excess                   # the part the benchmark does not explain
    s = resid.std(ddof=2)                                            # residual std (2 estimated parameters)
    se_alpha = s * np.sqrt(1 / n + bench_excess.mean() ** 2 / ((n - 1) * bench_excess.var()))
    t_alpha = alpha_m / se_alpha if s > 1e-10 else np.nan            # nan when compared with itself
    appraisal = alpha / (s * np.sqrt(12)) if s > 1e-10 else np.nan   # alpha per unit of residual risk

    # Information ratio: annualised mean active return / annualised tracking error
    tracking_error = active.std() * np.sqrt(12)
    ir = 12 * active.mean() / tracking_error if tracking_error > 1e-10 else np.nan

    # Max drawdown: worst fall from the highest value reached so far (starting value 1)
    wealth = (1 + r).cumprod()
    peak = wealth.cummax().clip(lower=1)

    return pd.Series({
        'mean return (ann.)':  12 * r.mean(),
        'volatility (ann.)':   np.sqrt(12) * r.std(),
        'Sharpe':              12 * excess.mean() / (np.sqrt(12) * excess.std()),
        'alpha (ann.)':        alpha,
        'alpha t-stat':        t_alpha,
        'beta':                beta,
        'information ratio':   ir,
        'appraisal ratio':     appraisal,
        'max drawdown':        (wealth / peak - 1).min(),
        'avg annual turnover': 12 * turnover.mean() if turnover is not None else np.nan,
    })


# ---- notebook cell 44 ------------------------------------------------------------
# [functions] 3.5 run_all

DEFAULTS = {'assets': ASSETS, 'fx_mode': FX_MODE, 'window': WINDOW, 'min_periods': None,
            'rebalance': REBAL, 'cost_bps': COST_BPS, 'live_start': LIVE_START}


def cumulative(r):
    """Growth of 1 EUR: the value 1 at the end of the month before the first return, then (1+r) compounded."""
    start = r.index[0] - pd.DateOffset(months=1)
    return pd.concat([pd.Series([1.0], index=[start]), (1 + r).cumprod()])


def run_all(params=None, data=None):
    """The whole pipeline for one set of assumptions (params overrides DEFAULTS).
    data = (prices_usd, eurusd, rates) from load_data; downloaded if not given."""
    p = {**DEFAULTS, **(params or {})}
    prices_usd, eurusd, rates = data if data is not None else load_data()
    assets = list(p['assets'])
    min_periods = p['min_periods'] or min(12, p['window'])

    # 1) EUR returns and target weights
    returns = to_eur_returns(prices_usd, eurusd, rates.eur_3m, rates.usd_3m, fx_mode=p['fx_mode'])
    weights = inverse_vol_weights(returns[assets], p['window'], min_periods)
    first = pd.Timestamp(p['live_start']) - pd.DateOffset(months=1)      # initial purchase
    assert first in weights.index, f'no weights at the end of {first:%b %Y}: start later'
    dates = weights.loc[first:].index

    # 2) Four portfolios, all through the same backtest settings
    def run(target):
        return backtest(returns, target, p['rebalance'], p['cost_bps'], p['live_start'])
    strategy = run(weights.loc[first:])
    equal = run(fixed_weights({a: 1 / len(assets) for a in assets}, dates))
    bench = run(fixed_weights(BENCH_6040, dates))
    avg = strategy[[f'w_{a}' for a in assets]].mean()
    hindsight = run(fixed_weights(dict(zip(assets, avg)), dates))
    results = {'Strategy': strategy, '1/n': equal, '60/40': bench, 'Avg weights (hindsight)': hindsight}

    # 3) Metrics: vs 60/40 (alpha, beta, IR) and vs 1/n (tracking error, active share)
    rf = rates.eur_3m.loc[strategy.index]
    years = len(strategy) / 12
    rows = {}
    for name, res in results.items():
        held = res[[c for c in res.columns if c.startswith('w_')]]
        held.columns = [c[2:] for c in held.columns]                        # 'w_SPY' -> 'SPY'
        for kind in ['gross', 'net']:
            stats = perf_stats(res[kind], bench[kind], rf, res['turnover'])
            stats['Sharpe std. error'] = np.sqrt((1 + stats['Sharpe'] ** 2 / 2) / years)   # Lo (2002)
            stats['tracking error vs 1/n'] = (res[kind] - equal[kind]).std() * np.sqrt(12)
            if sorted(held.columns) == sorted(assets):                     # same universe as 1/n
                stats['active share vs 1/n'] = (0.5 * (held - 1 / len(assets)).abs().sum(axis=1)).mean()
            else:
                stats['active share vs 1/n'] = np.nan                       # 60/40 holds other assets
            rows[(name, kind)] = stats

    return {'params': p, 'returns': returns, 'weights': weights, 'results': results,
            'rf': rf, 'table': pd.DataFrame(rows).T}


# ---- notebook cell 63 (Table 2: thesis-test definitions only) --------------------
key = ['mean return (ann.)', 'volatility (ann.)', 'Sharpe', 'Sharpe std. error', 'alpha (ann.)', 'alpha t-stat',
       'beta', 'information ratio', 'max drawdown', 'avg annual turnover']
tests = ['lower vol', 'smaller drawdown', 'Sharpe not worse', 'beta < 1']

def comparison_row(s, e, b):
    """Strategy metrics s, plus what the thesis test needs from 1/n (e) and 60/40 (b). All net of costs."""
    row = s[key].copy()
    for label, bm in [('1/n', e), ('60/40', b)]:
        row[f'vol {label}'] = bm['volatility (ann.)']
        row[f'max drawdown {label}'] = bm['max drawdown']
        row[f'Sharpe {label}'] = bm['Sharpe']
    # Thesis test, defined before looking at the results
    row['lower vol'] = row['volatility (ann.)'] < min(row['vol 1/n'], row['vol 60/40'])
    row['smaller drawdown'] = row['max drawdown'] > max(row['max drawdown 1/n'], row['max drawdown 60/40'])     # drawdowns are negative
    row['Sharpe not worse'] = row['Sharpe'] >= row['Sharpe 60/40'] - row['Sharpe std. error']  # one-sided, 1 SE
    row['beta < 1'] = row['beta'] < 1
    row['thesis holds'] = all(row[t] for t in tests)
    return row

def net_row(table, name):
    return table.loc[(name, 'net')]
