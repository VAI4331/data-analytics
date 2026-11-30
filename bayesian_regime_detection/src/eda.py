"""Explore processed Indian market data and save charts plus an interpretation report."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import plotly.graph_objects as go
import seaborn as sns
from plotly.subplots import make_subplots


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "processed" / "market_features.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "graphs"
REPORT_OUTPUT = PROJECT_ROOT / "outputs" / "reports" / "eda_report.txt"

sns.set_theme(style="whitegrid", context="notebook")


def _require_column(data: pd.DataFrame, column: str) -> pd.Series | None:
    if column not in data.columns:
        return None
    values = pd.to_numeric(data[column], errors="coerce")
    return values if values.notna().any() else None


def _save_line_chart(
    data: pd.DataFrame,
    columns: list[str],
    title: str,
    y_label: str,
    output_path: Path,
) -> None:
    available = [column for column in columns if _require_column(data, column) is not None]
    if not available:
        return

    fig, ax = plt.subplots(figsize=(13, 6))
    for column in available:
        ax.plot(data["Date"], pd.to_numeric(data[column], errors="coerce"), label=column)
    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel(y_label)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def create_charts(data: pd.DataFrame, output_dir: Path) -> list[str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    created: list[str] = []

    price_columns = [
        column
        for column in (
            "NIFTY50_Close",
            "NIFTY50_MA20",
            "NIFTY50_MA50",
            "NIFTY50_MA200",
        )
        if _require_column(data, column) is not None
    ]
    if "NIFTY50_Close" in price_columns:
        path = output_dir / "nifty50_price_moving_averages.png"
        _save_line_chart(
            data,
            price_columns,
            "NIFTY 50: Closing Price and Moving Averages",
            "Index points",
            path,
        )
        created.append(path.name)

    returns = _require_column(data, "NIFTY50_DailyReturn")
    if returns is not None:
        fig, ax = plt.subplots(figsize=(13, 5))
        ax.plot(data["Date"], returns * 100, linewidth=0.7, color="#35618f")
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_title("NIFTY 50 Daily Returns")
        ax.set_xlabel("Date")
        ax.set_ylabel("Return (%)")
        fig.tight_layout()
        path = output_dir / "nifty50_daily_returns.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        created.append(path.name)

        fig, ax = plt.subplots(figsize=(9, 5))
        sns.histplot(returns.dropna() * 100, bins=60, kde=True, ax=ax, color="#4c956c")
        ax.set_title("Distribution of NIFTY 50 Daily Returns")
        ax.set_xlabel("Daily return (%)")
        ax.set_ylabel("Trading days")
        fig.tight_layout()
        path = output_dir / "nifty50_return_distribution.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        created.append(path.name)

    volatility_column = "NIFTY50_Volatility20D"
    volatility = _require_column(data, volatility_column)
    if volatility is not None:
        fig, ax = plt.subplots(figsize=(13, 5))
        ax.plot(data["Date"], volatility * 100, color="#b55239")
        ax.set_title("NIFTY 50 Annualized 20-Day Realized Volatility")
        ax.set_xlabel("Date")
        ax.set_ylabel("Annualized volatility (%)")
        fig.tight_layout()
        path = output_dir / "nifty50_realized_volatility.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        created.append(path.name)

    volume = _require_column(data, "NIFTY50_Volume")
    if volume is not None and (volume > 0).any():
        fig, ax = plt.subplots(figsize=(13, 5))
        ax.bar(data["Date"], volume, width=1.0, color="#748cab")
        ax.set_title("NIFTY 50 Reported Trading Volume")
        ax.set_xlabel("Date")
        ax.set_ylabel("Volume (units as reported by source)")
        fig.tight_layout()
        path = output_dir / "nifty50_volume.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        created.append(path.name)

    rsi = _require_column(data, "NIFTY50_RSI14")
    if rsi is not None:
        fig, ax = plt.subplots(figsize=(13, 5))
        ax.plot(data["Date"], rsi, color="#7851a9")
        ax.axhline(70, linestyle="--", color="#ba4a4a", label="70 reference")
        ax.axhline(30, linestyle="--", color="#4c956c", label="30 reference")
        ax.set_ylim(0, 100)
        ax.set_title("NIFTY 50 14-Day Relative Strength Index")
        ax.set_xlabel("Date")
        ax.set_ylabel("RSI")
        ax.legend()
        fig.tight_layout()
        path = output_dir / "nifty50_rsi.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        created.append(path.name)

    vix = _require_column(data, "INDIAVIX_Close")
    if vix is not None:
        path = output_dir / "india_vix.png"
        _save_line_chart(
            data,
            ["INDIAVIX_Close"],
            "India VIX",
            "VIX index points",
            path,
        )
        created.append(path.name)

    # One interactive chart supports date-range inspection in a browser.
    interactive_columns = [
        column
        for column in ("NIFTY50_Close", "INDIAVIX_Close")
        if _require_column(data, column) is not None
    ]
    if interactive_columns:
        has_vix_and_nifty = set(interactive_columns) == {
            "NIFTY50_Close",
            "INDIAVIX_Close",
        }
        fig = (
            make_subplots(specs=[[{"secondary_y": True}]])
            if has_vix_and_nifty
            else go.Figure()
        )
        for column in interactive_columns:
            trace = go.Scatter(
                x=data["Date"],
                y=pd.to_numeric(data[column], errors="coerce"),
                mode="lines",
                name=column,
            )
            if has_vix_and_nifty:
                fig.add_trace(
                    trace,
                    secondary_y=(column == "INDIAVIX_Close"),
                )
            else:
                fig.add_trace(trace)
        fig.update_layout(
            title="Interactive Market Overview",
            xaxis_title="Date",
            template="plotly_white",
            hovermode="x unified",
        )
        if has_vix_and_nifty:
            fig.update_yaxes(title_text="NIFTY 50 index points", secondary_y=False)
            fig.update_yaxes(title_text="India VIX points", secondary_y=True)
        else:
            fig.update_yaxes(title_text="Index points")
        path = output_dir / "interactive_market_overview.html"
        fig.write_html(path, include_plotlyjs=True)
        created.append(path.name)

    return created


def _describe_period(data: pd.DataFrame) -> list[str]:
    lines = [
        f"Observations: {len(data)}",
        f"Date range: {data['Date'].min().date()} to {data['Date'].max().date()}",
    ]
    close = _require_column(data, "NIFTY50_Close")
    if close is not None:
        total_return = (close.iloc[-1] / close.iloc[0] - 1) * 100
        lines.append(
            "NIFTY 50 change across available observations: "
            f"{total_return:.2f}% (price change, not a risk-adjusted return)"
        )
    returns = _require_column(data, "NIFTY50_DailyReturn")
    if returns is not None:
        lines.append(f"Mean daily NIFTY 50 return: {returns.mean() * 100:.4f}%")
        lines.append(f"Daily return standard deviation: {returns.std() * 100:.4f}%")
    volatility = _require_column(data, "NIFTY50_Volatility20D")
    if volatility is not None:
        lines.append(
            "Latest annualized 20-day realized volatility: "
            f"{volatility.dropna().iloc[-1] * 100:.2f}%"
        )
    rsi = _require_column(data, "NIFTY50_RSI14")
    if rsi is not None:
        lines.append(f"Latest 14-day RSI: {rsi.dropna().iloc[-1]:.2f}")
    vix = _require_column(data, "INDIAVIX_Close")
    if vix is not None:
        lines.append(f"Latest India VIX close: {vix.dropna().iloc[-1]:.2f}")
    return lines


def write_report(data: pd.DataFrame, charts: list[str], report_path: Path) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    chart_lines = (
        [f"- {chart}" for chart in charts]
        if charts
        else ["- No charts were created; required feature columns were unavailable."]
    )
    lines = [
        "Bayesian Regime Detection Engine — Exploratory Data Analysis",
        "=" * 62,
        "",
        *_describe_period(data),
        "",
        "Financial interpretation:",
        "- Price and moving averages: show market level and smoothed trend. "
        "Moving-average crossovers are descriptive and can lag price changes.",
        "- Daily returns: show day-to-day percentage changes; extreme observations "
        "may be real market events and are not automatically removed.",
        "- Return distribution: helps inspect asymmetry and tail events; a bell-shaped "
        "distribution should not be assumed.",
        "- Realized volatility: rolling standard deviation of past returns, annualized "
        "using 252 trading days; it measures variability, not direction.",
        "- Trading volume: indicates reported trading activity when the source provides "
        "meaningful volume. Index volume may be unavailable or not comparable.",
        "- RSI: a bounded momentum indicator. The 30/70 lines are conventional "
        "references, not guaranteed reversal signals.",
        "- India VIX: option-implied near-term volatility expectations, not a forecast "
        "of whether prices will rise or fall.",
        "",
        "Caveats:",
        "- These charts describe historical data and do not establish causal effects.",
        "- Results depend on the input source, date range, and missing observations.",
        "- This exploratory report does not assign objective market-regime ground truth "
        "or provide investment advice.",
        "",
        "Generated charts:",
        *chart_lines,
    ]
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate market EDA charts and a financial interpretation report."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=REPORT_OUTPUT)
    args = parser.parse_args()

    if not args.input.is_file():
        raise FileNotFoundError(
            f"Feature CSV not found: {args.input}. Run "
            "src\\preprocessing.py and src\\feature_engineering.py first."
        )

    data = pd.read_csv(args.input)
    if "Date" not in data.columns:
        raise ValueError("Feature CSV must contain a 'Date' column.")
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
    invalid_dates = int(data["Date"].isna().sum())
    if invalid_dates:
        raise ValueError(f"Feature CSV contains {invalid_dates} invalid dates.")
    data = data.sort_values("Date").reset_index(drop=True)
    if data.empty:
        raise ValueError("Feature CSV contains no observations.")

    charts = create_charts(data, args.output_dir)
    write_report(data, charts, args.report)
    print(f"Analyzed rows: {len(data)}")
    print(f"Charts generated: {len(charts)}")
    print(f"Charts directory: {args.output_dir}")
    print(f"EDA report: {args.report}")


if __name__ == "__main__":
    main()
