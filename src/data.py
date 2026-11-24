"""Data acquisition for the volatility forecasting project.

Downloads daily index data from Yahoo Finance and saves each series to a
folder as a CSV with a Date index and a Close column.

Run from the project root with:  python src/data.py

The analysis uses the snapshot in data/raw/ (pulled 2026-07-24, checksums in
data/raw/SHA256SUMS). This script never overwrites a file there: to rebuild the
snapshot on a fresh clone it fills in whichever files are missing; if the
files already exist, a new pull is saved to a dated folder (data/pulls/YYYY-MM-DD/)
so the snapshot stays unchanged.
"""

from datetime import date
from pathlib import Path

import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PULLS_DIR = ROOT / "data" / "pulls"

# Ticker -> short name used for the CSV filename.
TICKERS = {
    "^GSPC": "spx",     # S&P 500 index level; realized volatility is computed from this
    "^VIX": "vix",      # 30-day implied volatility index (the market's own vol forecast)
    "^VIX3M": "vix3m",  # 3-month implied volatility (term-structure information)
    "^VVIX": "vvix",    # volatility of VIX (uncertainty about volatility itself)
}


def download_all(start: str = "1990-01-01") -> None:
    """Download every series, never overwriting an existing file in data/raw/."""
    snapshot_complete = all((RAW_DIR / f"{name}.csv").exists() for name in TICKERS.values())
    if snapshot_complete:
        out_dir = PULLS_DIR / date.today().isoformat()  # snapshot exists: save the new pull separately
    else:
        out_dir = RAW_DIR                               # fresh clone: rebuild the snapshot
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"saving to {out_dir}")

    for ticker, name in TICKERS.items():
        out = out_dir / f"{name}.csv"
        if out.exists():
            print(f"{ticker:8s} -> {out.name}: already exists, skipped")
            continue
        df = yf.download(ticker, start=start, auto_adjust=True, progress=False)
        if df.empty:
            print(f"WARNING: no data returned for {ticker}")
            continue
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df[["Close"]].to_csv(out)
        print(
            f"{ticker:8s} -> {out.name}: {len(df)} rows, "
            f"{df.index[0].date()} to {df.index[-1].date()}"
        )


if __name__ == "__main__":
    download_all()
