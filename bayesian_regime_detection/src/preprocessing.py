"""Validate, clean, and document raw daily market observations."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "raw" / "market_data.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "processed" / "market_cleaned.csv"


def preprocess_data(
    raw: pd.DataFrame, anchor_column: str = "NIFTY50_Close"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clean dates and numeric fields without fabricating missing prices."""
    data = raw.copy()
    if "Date" not in data.columns:
        raise ValueError("Input data must contain a 'Date' column.")
    if anchor_column not in data.columns:
        raise ValueError(
            f"Required anchor price '{anchor_column}' is missing. "
            f"Available columns: {list(data.columns)}"
        )

    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
    invalid_dates = int(data["Date"].isna().sum())
    if invalid_dates:
        raise ValueError(f"Found {invalid_dates} rows with invalid or missing dates.")

    rows_before = len(data)
    duplicates_removed = int(data.duplicated(subset=["Date"], keep="last").sum())
    data = (
        data.drop_duplicates(subset=["Date"], keep="last")
        .sort_values("Date")
        .reset_index(drop=True)
    )

    numeric_columns = [column for column in data.columns if column != "Date"]
    conversion_failures: dict[str, int] = {}
    for column in numeric_columns:
        original_non_null = data[column].notna()
        data[column] = pd.to_numeric(data[column], errors="coerce")
        conversion_failures[column] = int(
            (original_non_null & data[column].isna()).sum()
        )

    data[numeric_columns] = data[numeric_columns].replace(
        [np.inf, -np.inf], np.nan
    )
    missing_before_anchor_drop = data[numeric_columns].isna().sum()

    # Rows without the broad-market close cannot support the main return series.
    missing_anchor_rows = int(data[anchor_column].isna().sum())
    data = data.dropna(subset=[anchor_column]).reset_index(drop=True)
    missing_after = data[numeric_columns].isna().sum()

    missing_report = pd.DataFrame(
        {
            "missing_before_anchor_drop": missing_before_anchor_drop,
            "missing_after_cleaning": missing_after,
            "missing_percent_after_cleaning": (
                missing_after.div(max(len(data), 1)).mul(100).round(2)
            ),
            "conversion_failures": pd.Series(conversion_failures),
        }
    ).fillna(0)
    missing_report.index.name = "column"
    missing_report = missing_report.reset_index()

    if data.empty:
        raise ValueError(
            f"No rows remain after requiring a valid '{anchor_column}' value."
        )

    data.attrs["rows_before"] = rows_before
    data.attrs["duplicates_removed"] = duplicates_removed
    data.attrs["missing_anchor_rows_removed"] = missing_anchor_rows
    return data, missing_report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Clean raw market data and create a missing-value report."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--anchor-column", default="NIFTY50_Close")
    args = parser.parse_args()

    if not args.input.is_file():
        raise FileNotFoundError(
            f"Raw CSV not found: {args.input}. Run src\\data_collection.py first."
        )

    raw = pd.read_csv(args.input)
    cleaned, missing_report = preprocess_data(raw, args.anchor_column)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(args.output, index=False)
    report_path = args.output.with_name("missing_values_report.csv")
    missing_report.to_csv(report_path, index=False)

    print(f"Input rows: {cleaned.attrs['rows_before']}")
    print(f"Rows after cleaning: {len(cleaned)}")
    print(f"Duplicate dates removed: {cleaned.attrs['duplicates_removed']}")
    print(
        f"Rows missing {args.anchor_column} removed: "
        f"{cleaned.attrs['missing_anchor_rows_removed']}"
    )
    print(f"Cleaned data: {args.output}")
    print(f"Missing-value report: {report_path}")


if __name__ == "__main__":
    main()
