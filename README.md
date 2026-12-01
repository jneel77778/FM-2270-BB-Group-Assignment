# Inverse-volatility portfolio for a euro family office

Group BB, 2270 Financial Modelling, Nova SBE (MSc Finance).

Streamlit app for our group project. It backtests a portfolio of six ETFs (SPY, EFA, VNQ, GLD, IEF, TIP), weighted by inverse volatility and measured in euros with the bond ETFs hedged, against an equal-weight (1/n) and a 60/40 portfolio. You can change one assumption at a time and see how the results and the benchmark comparison change. The default settings reproduce Table 1 of the prospectus.

Live app: https://fm-2270-bb-group-assignment.streamlit.app/

## Run locally
    pip install -r requirements.txt
    streamlit run app.py

Tested with Python 3.13. Run the tests with `pytest`.

## Data
Monthly data, December 2004 to October 2026, from free sources:

| Data | Source |
|---|---|
| ETF prices (adjusted closes) and EURUSD | Yahoo Finance (`yfinance`) |
| Euro 3-month rate (Euribor) | ECB Data Portal |
| US 3-month interbank rate | FRED (St. Louis Fed) |

The app starts from a saved snapshot in `data/`, the data used in the prospectus. "Load latest data" downloads the series again.

## Relation to the notebook
`strategy.py` contains the notebook's functions, copied unchanged. The app only calls them, and `tests/test_consistency.py` checks that it reproduces the notebook's Table 1 and Table 2.

## Files
| File | Purpose |
|---|---|
| `app.py` | the Streamlit interface |
| `strategy.py` | the notebook's code (see above) |
| `make_snapshot.py` | one-off: saves the downloaded data to `data/` |
| `data/` | data snapshot (fallback and tests) |
| `tests/test_consistency.py` | consistency tests |
| `requirements.txt` | pinned package versions |

## AI use
The app's code was written with Claude Code from our specification. See the AI-use section of the prospectus.

Backtest for a university project, not investment advice.
