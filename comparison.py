"""Compare Lunch Money spending for a given date against the prior month.

This script fetches spending data for the month that contains the comparison
 date and plots cumulative spending alongside the equivalent point in the
 previous month. The comparison date defaults to today but can be provided as a
 command-line argument.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from typing import Iterable, Optional

import matplotlib.pyplot as plt
import pandas as pd
import requests
from dotenv import load_dotenv

# Load the .env file for API credentials.
load_dotenv()

LM_API_KEY = os.getenv("LM_API_KEY")
LM_HOSTNAME = os.getenv("LM_HOSTNAME")

if not LM_API_KEY or not LM_HOSTNAME:
    print("LM_API_KEY and LM_HOSTNAME must be set in the environment or .env file.")
    sys.exit(1)

HEADERS = {"Authorization": f"Bearer {LM_API_KEY}"}
TRANSACTIONS_URL = f"{LM_HOSTNAME}/v1/transactions"


def parse_args() -> pd.Timestamp:
    """Parse command-line arguments and return the comparison date."""

    parser = argparse.ArgumentParser(
        description=(
            "Compare Lunch Money spending for a specific date against the same "
            "point in the previous month."
        )
    )
    parser.add_argument(
        "-d",
        "--date",
        help="Comparison date in YYYY-MM-DD format. Defaults to today if omitted.",
    )

    args = parser.parse_args()

    if args.date:
        try:
            return pd.to_datetime(args.date).normalize()
        except ValueError as exc:  # pragma: no cover - argparse exits via error
            parser.error(f"Invalid date '{args.date}': {exc}")
    return pd.Timestamp.today().normalize()


def month_boundaries(comparison_date: pd.Timestamp) -> tuple[pd.Timestamp, ...]:
    """Return the start/end of the comparison month and the previous month."""

    start_current_month = comparison_date.replace(day=1)
    end_current_month = start_current_month + pd.offsets.MonthEnd(0)

    start_previous_month = (start_current_month - pd.DateOffset(months=1)).replace(day=1)
    end_previous_month = start_previous_month + pd.offsets.MonthEnd(0)

    return (
        start_current_month,
        end_current_month,
        start_previous_month,
        end_previous_month,
    )


def fetch_transactions(start_date: pd.Timestamp, end_date: pd.Timestamp) -> list[dict]:
    """Fetch transactions from Lunch Money between the provided dates."""

    params = {
        "start_date": start_date.strftime("%Y-%m-%d"),
        # Add an extra day to make sure the final day is included.
        "end_date": (end_date + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
    }

    response = requests.get(TRANSACTIONS_URL, headers=HEADERS, params=params, timeout=30)
    try:
        response.raise_for_status()
    except requests.HTTPError as exc:  # pragma: no cover - depends on API
        print(f"Error fetching transactions: {exc}")
        sys.exit(1)

    return response.json().get("transactions", [])


def prepare_transactions(transactions: Iterable[dict]) -> pd.DataFrame:
    """Convert transactions into a filtered, sorted DataFrame."""

    df = pd.DataFrame(transactions)
    if df.empty:
        return df.assign(
            date=pd.Series(dtype="datetime64[ns]"),
            amount=pd.Series(dtype="float64"),
            exclude_from_totals=pd.Series(dtype="bool"),
            is_income=pd.Series(dtype="bool"),
            day=pd.Series(dtype="int64"),
            cumulative=pd.Series(dtype="float64"),
        )

    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d")
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce").fillna(0.0)
    df["exclude_from_totals"] = df["exclude_from_totals"].astype(bool)
    df["is_income"] = df["is_income"].astype(bool)

    # Remove income transactions or those explicitly excluded from totals.
    df = df[(~df["exclude_from_totals"]) & (~df["is_income"])].copy()

    if df.empty:
        return df.assign(
            day=pd.Series(dtype="int64"),
            cumulative=pd.Series(dtype="float64"),
        )

    df = df.sort_values("date").reset_index(drop=True)
    df["day"] = df["date"].dt.day
    df["cumulative"] = df["amount"].cumsum()

    return df


def cumulative_up_to_day(df: pd.DataFrame, target_day: int) -> Optional[float]:
    """Return the latest cumulative total on or before the provided day."""

    if df.empty:
        return None

    prior_days = df[df["day"] <= target_day]
    if not prior_days.empty:
        day = prior_days["day"].max()
    else:
        # No transactions before the target day; fall back to the earliest day.
        day = int(df["day"].min())

    cumulative_series = df.loc[df["day"] == day, "cumulative"]
    if cumulative_series.empty:
        return None
    return float(cumulative_series.iloc[-1])


def build_summary(
    current_total: float,
    previous_total: Optional[float],
    comparison_date: pd.Timestamp,
) -> str:
    """Generate the summary text displayed on the chart and in the console."""

    comparison_label = comparison_date.strftime("%Y-%m-%d")
    previous_label = (comparison_date - pd.DateOffset(months=1)).strftime("%B %Y")

    summary_lines = [f"Spending by {comparison_label}: ${current_total:,.2f}"]

    if previous_total is None:
        summary_lines.append(
            f"No recorded spending at the same point in {previous_label}."
        )
        return "\n".join(summary_lines)

    diff = round(current_total - previous_total, 2)
    if diff > 0:
        summary_lines.append(
            f"${abs(diff):,.2f} more than the same point in {previous_label}."
        )
    elif diff < 0:
        summary_lines.append(
            f"${abs(diff):,.2f} less than the same point in {previous_label}."
        )
    else:
        summary_lines.append(
            f"Matched the same point in {previous_label}."
        )

    return "\n".join(summary_lines)


def plot_spending(
    current_month_df: pd.DataFrame,
    current_to_date_df: pd.DataFrame,
    future_df: pd.DataFrame,
    last_month_df: pd.DataFrame,
    comparison_date: pd.Timestamp,
    summary_text: str,
    output_path: str,
) -> None:
    """Plot spending for the current month and the previous month."""

    fig, ax = plt.subplots(figsize=(10, 6))

    # Annotate the chart with the summary comparison.
    fig.text(
        0.02,
        0.78,
        summary_text,
        transform=ax.transAxes,
        fontsize=12,
        bbox=dict(facecolor="white", alpha=0.8),
    )

    last_month_label = (comparison_date - pd.DateOffset(months=1)).strftime("%B %Y")
    current_month_label = comparison_date.strftime("%B %Y")

    if not last_month_df.empty:
        ax.plot(
            last_month_df["day"],
            last_month_df["cumulative"],
            marker="o",
            linestyle="--",
            color="blue",
            label=f"{last_month_label}",
        )

    if not current_to_date_df.empty:
        ax.plot(
            current_to_date_df["day"],
            current_to_date_df["cumulative"],
            marker="o",
            linestyle="-",
            color="green",
            label=f"{current_month_label} (to {comparison_date.strftime('%d')})",
        )
    else:
        # Show a baseline when there is no spending yet.
        ax.plot(
            [comparison_date.day],
            [0],
            marker="o",
            linestyle="",
            color="green",
            label=f"{current_month_label} (no spending yet)",
        )

    if not future_df.empty:
        # Include the last known to-date point so the faded line continues smoothly.
        if not current_to_date_df.empty:
            future_plot_df = pd.concat(
                [current_to_date_df.tail(1), future_df], ignore_index=True
            ).drop_duplicates(subset="day", keep="last")
        else:
            future_plot_df = future_df

        ax.plot(
            future_plot_df["day"],
            future_plot_df["cumulative"],
            marker="o",
            linestyle="--",
            color="green",
            alpha=0.3,
            label=f"{current_month_label} (future)",
        )

    ax.set_xlabel("Day of the Month")
    ax.set_ylabel("Cumulative Amount Spent")
    ax.set_title("Cumulative Spending Comparison")
    ax.legend()
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
    fig.tight_layout()

    plt.savefig(output_path)
    plt.close(fig)


def main() -> None:
    comparison_date = parse_args()

    (
        start_current_month,
        end_current_month,
        start_previous_month,
        end_previous_month,
    ) = month_boundaries(comparison_date)

    today = pd.Timestamp.today().normalize()
    # Only request up to today for the active month to avoid requesting future data.
    current_month_fetch_end = min(today, end_current_month)

    current_transactions = fetch_transactions(start_current_month, current_month_fetch_end)
    current_month_df = prepare_transactions(current_transactions)

    last_month_transactions = fetch_transactions(start_previous_month, end_previous_month)
    last_month_df = prepare_transactions(last_month_transactions)

    # Create helpful subsets for plotting and calculations.
    current_to_date_df = current_month_df[current_month_df["date"] <= comparison_date]
    future_df = current_month_df[current_month_df["date"] > comparison_date]

    current_total = cumulative_up_to_day(current_month_df, comparison_date.day) or 0.0

    # Determine the equivalent day in the previous month proportionally.
    equivalent_day_ratio = comparison_date.day / comparison_date.days_in_month
    equivalent_day = math.ceil(
        equivalent_day_ratio * start_previous_month.days_in_month
    )
    equivalent_day = min(equivalent_day, start_previous_month.days_in_month)

    previous_total = cumulative_up_to_day(last_month_df, equivalent_day)

    summary_text = build_summary(current_total, previous_total, comparison_date)
    print(summary_text)

    output_filename = f"{comparison_date.strftime('%Y-%m-%d')}-cumulative_spending_comparison.png"
    plot_spending(
        current_month_df,
        current_to_date_df,
        future_df,
        last_month_df,
        comparison_date,
        summary_text,
        output_filename,
    )


if __name__ == "__main__":
    main()
