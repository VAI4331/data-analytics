"""Calculate causal price, return, volatility, and momentum features."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "processed" / "market_cleaned.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "processed" / "market_features.csv"
TRADING_DAYS_PER_YEAR = 252


def calculate_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Calculate Wilder-style RSI using only current and past observations."""
    change = close.diff()
    gains = change.clip(lower=0)
    losses = -change.clip(upper=0)
    average_gain = gains.ewm(
        alpha=1 / period, min_periods=period, adjust=False
    ).mean()
    average_loss = losses.ewm(
        alpha=1 / period, min_periods=period, adjust=False
    ).mean()
    relative_strength = average_gain / average_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + relative_strength))
    rsi = rsi.mask((average_loss == 0) & (average_gain > 0), 100)
    rsi = rsi.mask((average_gain == 0) & (average_loss > 0), 0)
    rsi = rsi.mask((average_gain == 0) & (average_loss == 0), 50)
    return rsi


def engineer_features(
    cleaned: pd.DataFrame, volatility_window: int = 20
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Append lag-aware features and return a diagnostic outlier summary."""
    if "Date" not in cleaned.columns:
        raise ValueError("Input data must contain a 'Date' column.")
    if volatility_window < 2:
        raise ValueError("The volatility window must be at least 2 trading days.")

    data = cleaned.copy()
    data["Date"] = pd.to_datetime(data["Date"], errors="raise")
    data = data.sort_values("Date").reset_index(drop=True)

    close_columns = [
        column
        for column in data.columns
        if column.endswith("_Close") and pd.api.types.is_numeric_dtype(data[column])
    ]
    if not close_columns:
        raise ValueError("No numeric '*_Close' price columns were found.")

    diagnostic_columns: list[str] = []
    for close_column in close_columns:
        prefix = close_column.removesuffix("_Close")
        close = data[close_column]
        returns_column = f"{prefix}_DailyReturn"
        data[returns_column] = close.pct_change(fill_method=None)
        diagnostic_columns.append(returns_column)

        for window in (20, 50, 200):
            moving_average = f"{prefix}_MA{window}"
            data[moving_average] = close.rolling(
                window=window, min_periods=window
            ).mean()

        daily_return = data[returns_column]
        volatility_column = f"{prefix}_Volatility{volatility_window}D"
        data[volatility_column] = (
            daily_return.rolling(
                window=volatility_window, min_periods=volatility_window
            ).std()
            * np.sqrt(TRADING_DAYS_PER_YEAR)
        )
        diagnostic_columns.extend([volatility_column])

        if prefix == "NIFTY50":
            data[f"{prefix}_RSI14"] = calculate_rsi(close, period=14)
            diagnostic_columns.append(f"{prefix}_RSI14")

    # Outliers are reported for review, not clipped or removed automatically.
    outlier_rows = []
    for column in diagnostic_columns:
        values = data[column].dropna()
        if values.empty:
            continue
        q1, q3 = values.quantile([0.25, 0.75])
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        outlier_count = int(((values < lower_bound) | (values > upper_bound)).sum())
        outlier_rows.append(
            {
                "feature": column,
                "lower_iqr_bound": lower_bound,
                "upper_iqr_bound": upper_bound,
                "outlier_count": outlier_count,
                "observations": len(values),
            }
        )

    outlier_report = pd.DataFrame(
        outlier_rows,
        columns=[
            "feature",
            "lower_iqr_bound",
            "upper_iqr_bound",
            "outlier_count",
            "observations",
        ],
    )
    return data, outlier_report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create market returns, moving averages, volatility, and RSI."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--volatility-window", type=int, default=20)
    args = parser.parse_args()

    if not args.input.is_file():
        raise FileNotFoundError(
            f"Cleaned CSV not found: {args.input}. Run src\\preprocessing.py first."
        )

    cleaned = pd.read_csv(args.input)
    featured, outlier_report = engineer_features(
        cleaned, volatility_window=args.volatility_window
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    featured.to_csv(args.output, index=False)
    outlier_path = args.output.with_name("outlier_report.csv")
    outlier_report.to_csv(outlier_path, index=False)

    print(f"Rows: {len(featured)}")
    print(f"Features added: {len(featured.columns) - len(cleaned.columns)}")
    print(f"Feature dataset: {args.output}")
    print(f"Outlier diagnostics: {outlier_path}")
    print(
        "Note: initial rolling-window rows are expected to contain missing values; "
        "do not fill them with future data."
    )


if __name__ == "__main__":
    main()
