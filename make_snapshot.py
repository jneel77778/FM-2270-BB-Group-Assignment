"""One-off: download the data with the notebook's load_data and save it to data/.

The app only reads these files if the live download fails (and the tests use them, so they run offline).
Run from the repository folder:  python make_snapshot.py
"""
import os
from datetime import date

import strategy

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')


def main():
    prices_usd, eurusd, rates = strategy.load_data(strategy.START, strategy.END)
    os.makedirs(DATA_DIR, exist_ok=True)
    prices_usd.to_csv(os.path.join(DATA_DIR, 'prices_usd.csv'), float_format='%.17g')
    eurusd.to_csv(os.path.join(DATA_DIR, 'eurusd.csv'), float_format='%.17g')
    rates.to_csv(os.path.join(DATA_DIR, 'rates.csv'), float_format='%.17g')
    with open(os.path.join(DATA_DIR, 'snapshot_date.txt'), 'w') as f:
        f.write(date.today().isoformat() + '\n')
    print(f'Saved {len(prices_usd)} months ({prices_usd.index[0]:%b %Y} to {prices_usd.index[-1]:%b %Y}) to {DATA_DIR}')


if __name__ == '__main__':
    main()
