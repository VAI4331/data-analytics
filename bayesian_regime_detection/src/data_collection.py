"""Collect daily Indian market index data or validate a user-supplied CSV."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import pandas as pd
import yfinance as yf


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "raw" / "market_data.csv"

INDICES = {
    "NIFTY50": "^NSEI",
    "NIFTYBANK": "^NSEBANK",
    "INDIAVIX": "^INDIAVIX",
}

PRICE_COLUMNS = ("Open", "High", "Low", "Close", "Adj Close", "Volume")


def _download_index(name: str, ticker: str, start: str, end: str) -> pd.DataFrame:
    """Download one index and return its available OHLCV columns."""
    data = yf.download(
        ticker,
        start=start,
        end=end,
        auto_adjust=False,
        group_by="column",
        multi_level_index=False,
        progress=False,
        threads=False,
    )
    if data.empty:
        raise RuntimeError(
            f"No data returned for {name} ({ticker}). "
            "Check the ticker, date range, and internet connection."
        )

    # Keep this robust to yfinance returning tuple/MultiIndex column labels.
    data.columns = [
        next((part for part in column if str(part).strip() in PRICE_COLUMNS), column[0])
        if isinstance(column, tuple)
        else column
        for column in data.columns
    ]
    data.columns = [str(column).strip() for column in data.columns]
    available = [column for column in PRICE_COLUMNS if column in data.columns]
    if "Close" not in available:
        raise ValueError(f"{name} data has no Close column; received {list(data.columns)}")

    data = data.loc[:, available].copy()
    dates = pd.DatetimeIndex(pd.to_datetime(data.index))
    if dates.tz is not None:
        # Keep the exchange's calendar date instead of shifting it to UTC.
        dates = dates.tz_localize(None)
    data.index = dates.normalize()
    data.index.name = "Date"
    data = data.rename(columns={column: f"{name}_{column.replace(' ', '')}" for column in available})
    return data


def collect_market_data(start: str, end: str) -> pd.DataFrame:
    """Download and date-align the three requested Indian market indices."""
    if pd.Timestamp(start) >= pd.Timestamp(end):
        raise ValueError("The start date must be earlier than the end date.")

    frames = [
        _download_index(name, ticker, start, end)
        for name, ticker in INDICES.items()
    ]
    combined = pd.concat(frames, axis=1, join="outer").sort_index()
    return combined.rename_axis("Date").reset_index()


def load_uploaded_csv(input_path: Path) -> pd.DataFrame:
    """Load a CSV with a Date column, remove duplicate dates, and sort it."""
    if not input_path.is_file():
        raise FileNotFoundError(f"Input CSV does not exist: {input_path}")

    data = pd.read_csv(input_path)
    if "Date" not in data.columns:
        raise ValueError(
            "Uploaded CSV must contain a 'Date' column and one or more data columns."
        )
    if len(data.columns) < 2:
        raise ValueError("Uploaded CSV must contain at least one data column besides Date.")

    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
    invalid_dates = int(data["Date"].isna().sum())
    if invalid_dates:
        raise ValueError(f"Uploaded CSV contains {invalid_dates} invalid or missing dates.")

    data = data.drop_duplicates(subset=["Date"], keep="last")
    return data.sort_values("Date").reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download Indian market index data or prepare an uploaded CSV."
    )
    parser.add_argument(
        "--start",
        default="2015-01-01",
        help="Inclusive start date for Yahoo Finance downloads (default: 2015-01-01).",
    )
    parser.add_argument(
        "--end",
        default=date.today().isoformat(),
        help="Exclusive end date for downloads (default: today).",
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        help="Optional CSV with a Date column; skips Yahoo Finance download.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Output CSV path (default: {DEFAULT_OUTPUT}).",
    )
    args = parser.parse_args()

    if args.input_csv:
        market_data = load_uploaded_csv(args.input_csv)
        print(f"Loaded CSV: {args.input_csv}")
    else:
        market_data = collect_market_data(args.start, args.end)
        print(f"Downloaded data from {args.start} through {args.end} (end exclusive).")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    market_data.to_csv(args.output, index=False)
    print(f"Rows: {len(market_data)}")
    print(f"Columns: {', '.join(market_data.columns)}")
    print(f"Saved raw market data to: {args.output}")


if __name__ == "__main__":
    main()
