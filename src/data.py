"""Data acquisition for the volatility forecasting project.

Downloads daily index data from Yahoo Finance and saves each series to a
folder as a CSV with a Date index and a Close column.

Run from the project root with:  python src/data.py

The analysis uses the snapshot in data/raw/ (pulled 2026-07-25, values through
2026-07-23, checksums in data/raw/SHA256SUMS). This script never overwrites a file there: to rebuild the
snapshot on a fresh clone it fills in whichever files are missing, stops each series at the date of its
last value in the snapshot and compares every file with its recorded checksum; if the
files already exist, a new pull is saved to a dated folder (data/pulls/YYYY-MM-DD/)
so the snapshot stays unchanged. A new pull runs to the day it is made. Notebook 08 makes the study's one
later pull this way.
"""

import hashlib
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

# The date of the last value in each snapshot file (protocol, note of 2026-12-06). A rebuild stops there.
SNAPSHOT_LAST = {"spx": "2026-07-23", "vix": "2026-07-23", "vix3m": "2026-07-17", "vvix": "2026-07-23"}
# The snapshot's S&P 500 file ends with one more row, for 2026-07-24, that holds no value (same note). A rebuild
# writes that row too: without it the rebuilt file cannot match its checksum.
SNAPSHOT_EMPTY_ROW = {"spx": "2026-07-24"}


def check_snapshot() -> bool:
    """Compare each file of the snapshot in data/raw/ with its recorded SHA-256 checksum and print the result.

    A file that differs is not the file the analysis used: for example, the source has revised a value since
    the snapshot was pulled. Returns True when all four files match.
    """
    recorded = {}
    for line in (RAW_DIR / "SHA256SUMS").read_text().splitlines():
        checksum, filename = line.split()
        recorded[filename] = checksum

    all_match = True
    for name in TICKERS.values():
        file = RAW_DIR / f"{name}.csv"
        if not file.exists():
            result = "missing"
        elif hashlib.sha256(file.read_bytes()).hexdigest() == recorded[file.name]:
            result = "matches the recorded checksum"
        else:
            result = "DIFFERS from the recorded checksum"
        print(f"{file.name}: {result}")
        all_match = all_match and result.startswith("matches")
    return all_match


def download_all(start: str = "1990-01-01", out_dir=None) -> Path:
    """Download every series, never overwriting an existing file.

    With no `out_dir`: a fresh clone gets the snapshot rebuilt in data/raw/, and a machine that already has
    the snapshot gets a new pull in data/pulls/<today>/. `out_dir` names the folder of a new pull explicitly
    (notebook 08 uses it); it may not be data/raw/ once the snapshot is complete. Returns the folder used.

    A download into data/raw/ is a rebuild of the snapshot: each series stops at the date of its last value in
    the snapshot, and at the end the files are compared with their recorded checksums. A file that differs is
    reported and left in place. A new pull runs to the day it is made.
    """
    snapshot_complete = all((RAW_DIR / f"{name}.csv").exists() for name in TICKERS.values())
    if out_dir is not None:
        out_dir = Path(out_dir).resolve()
        if snapshot_complete and out_dir == RAW_DIR.resolve():
            raise ValueError("data/raw/ holds the snapshot and is never written to again; name another folder")
    elif snapshot_complete:
        out_dir = PULLS_DIR / date.today().isoformat()  # snapshot exists: save the new pull separately
    else:
        out_dir = RAW_DIR                               # fresh clone: rebuild the snapshot
    out_dir.mkdir(parents=True, exist_ok=True)
    rebuild = out_dir.resolve() == RAW_DIR.resolve()    # a download into data/raw/ rebuilds the snapshot
    print(f"saving to {out_dir.relative_to(ROOT) if out_dir.is_relative_to(ROOT) else out_dir.name}")

    for ticker, name in TICKERS.items():
        out = out_dir / f"{name}.csv"
        if out.exists():
            print(f"{ticker:8s} -> {out.name}: already exists, skipped")
            continue
        end = None                                      # a new pull runs to the day it is made
        if rebuild:                                     # yfinance leaves the `end` day out, so one day is added
            end = str((pd.Timestamp(SNAPSHOT_LAST[name]) + pd.Timedelta(days=1)).date())
        df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
        if df.empty:
            print(f"WARNING: no data returned for {ticker}")
            continue
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        close = df[["Close"]].copy()
        if rebuild and name in SNAPSHOT_EMPTY_ROW:      # the snapshot's row without a value
            close.loc[pd.Timestamp(SNAPSHOT_EMPTY_ROW[name]), "Close"] = float("nan")
        close.to_csv(out, lineterminator="\n")          # the same line ending on every system
        print(
            f"{ticker:8s} -> {out.name}: {len(close)} rows, "
            f"{close.index[0].date()} to {close.index[-1].date()}"
        )
    if rebuild and not check_snapshot():
        print("data/raw/ does not hold the snapshot the analysis used: see the lines above")
    return out_dir


if __name__ == "__main__":
    download_all()
