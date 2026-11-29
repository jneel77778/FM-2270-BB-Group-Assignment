# FM-2270-BB-Group-Assignment
Group Assignment (Group BB) for the 2270 Financial Modelling course at Nova SBE as part of the MSc in Finance.

## Inverse-volatility portfolio for a euro family office: interactive app

The app shows the backtest from our project notebook (submitted with the prospectus): a portfolio of six ETFs (SPY, EFA, VNQ, GLD, IEF, TIP) weighted by inverse volatility, measured in EUR with the bond ETFs hedged against the dollar, compared with an equal-weight portfolio (1/n) and a 60/40 portfolio (SPY/AGG). You can change one assumption at a time (currency treatment, volatility window, rebalancing frequency, trading cost, defensive bond, period) and see:

- the key figures against 60/40 (mean return, volatility, Sharpe ratio, maximum drawdown)
- the growth of EUR 1
- calendar-year returns
- the full metrics table for Strategy, 1/n and 60/40
- the four-part thesis check from the notebook's Table 2
- drawdowns and weights over time
- risk over time (rolling volatility and beta)

**The default settings reproduce the prospectus (Table 1 of the notebook).**

**Live app:** https://fm-2270-bb-group-assignment.streamlit.app/

> The free Streamlit Community Cloud app goes to sleep when it isn't used. The first visit may take a minute while it wakes up.

## Run locally
Tested with Python 3.13 (pandas 3 needs Python 3.11 or later).

```bash
pip install -r requirements.txt
streamlit run app.py
```

To run the consistency tests (offline, under a minute): `pip install pytest`, then `pytest`.

On macOS with the python.org installer, **Load latest data** can fail with `CERTIFICATE_VERIFY_FAILED` for the ECB and FRED downloads. If that happens, run *Install Certificates.command* from your Python folder in Applications. Until then, the app stays on the snapshot (see below).

## Data
Everything is monthly, December 2004 to October 2026, from free sources (no API keys):

| Data | Source |
|---|---|
| ETF prices (adjusted closes) and EURUSD | Yahoo Finance (`yfinance`) |
| Euro 3-month rate (Euribor) | ECB Data Portal |
| US 3-month interbank rate | FRED (St. Louis Fed) |

**Snapshot first, live on request.** The app starts from the snapshot in `data/`, the same data as the prospectus. It was downloaded with the notebook's `load_data` through `make_snapshot.py`, and its date is in `data/snapshot_date.txt`. This makes the app start instantly. The sidebar button **Load latest data** runs `load_data` live, which takes up to a minute, and keeps the result cached for a day. If the download fails, the app stays on the snapshot and shows a warning. The tests also use the snapshot, so they run without network access.

## Consistency with the notebook
- **`strategy.py`** holds the notebook's functions and parameters, **copied verbatim**. The only changes are a header comment, the omitted notebook-only lines, and a `SHOW_FIGURES` switch so the app can draw figures without `plt.show()`. The app adds no finance logic: it calls `run_all` for the chosen settings. For a shorter period it cuts the results to that period and recomputes `perf_stats`, exactly as the notebook's Table 2 sub-period rows do.
- **`tests/test_consistency.py`** checks that:
  - with the default settings, the app's metrics equal `run_all`'s own table exactly
  - the results match the notebook's saved Table 1, and each control matches its Table 2 row
  - Jan–Dec 2022 matches the "Only 2022" row
  - the data behind every chart equal what the notebook's figure functions plot (the app draws them with Plotly; the notebook keeps its matplotlib figures)

## Files
| File | Purpose |
|---|---|
| `app.py` | the Streamlit interface |
| `strategy.py` | the notebook's code (see above) |
| `make_snapshot.py` | one-off: saves the downloaded data to `data/` |
| `data/` | data snapshot (fallback and tests) |
| `tests/test_consistency.py` | consistency tests |
| `requirements.txt` | pinned package versions |

*Backtest for a university project; not investment advice.*
