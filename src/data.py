"""Data acquisition for the volatility forecasting project.

Downloads daily index data from Yahoo Finance and saves each series to
data/raw/ as a CSV with a Date index and a Close column.

Run from the project root with:  python src/data.py
"""

from pathlib import Path

import pandas as pd
import yfinance as yf

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"

# Ticker -> short name used for the CSV filename.
TICKERS = {
    "^GSPC": "spx",     # S&P 500 index level; realized volatility is computed from this
    "^VIX": "vix",      # 30-day implied volatility index (the market's own vol forecast)
    "^VIX3M": "vix3m",  # 3-month implied volatility (term-structure information)
    "^VVIX": "vvix",    # volatility of VIX (uncertainty about volatility itself)
}


def download_all(start: str = "1990-01-01") -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for ticker, name in TICKERS.items():
        df = yf.download(ticker, start=start, auto_adjust=True, progress=False)
        if df.empty:
            print(f"WARNING: no data returned for {ticker}")
            continue
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        out = RAW_DIR / f"{name}.csv"
        df[["Close"]].to_csv(out)
        print(
            f"{ticker:8s} -> {out.name}: {len(df)} rows, "
            f"{df.index[0].date()} to {df.index[-1].date()}"
        )


if __name__ == "__main__":
    download_all()
