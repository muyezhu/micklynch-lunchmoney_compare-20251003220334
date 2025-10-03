from dotenv import load_dotenv
import os
import requests
import math
import pandas as pd
import matplotlib.pyplot as plt
import sys
import argparse

# Load the .env file
load_dotenv()

# Get the value of the 'LM_API' environmental variable
lm_api = os.getenv('LM_API_KEY')
lm_hostname = os.getenv('LM_HOSTNAME')

# Set the headers for the request
headers = {
    "Authorization": f"Bearer {lm_api}"
}

def get_transactions(start_date, end_date):
    """
    Fetches and processes transactions from the Lunch Money API for a given date range.
    """
    url = f"{lm_hostname}/v1/transactions"
    params = {
        "start_date": start_date.strftime('%Y-%m-%d'),
        "end_date": end_date.strftime('%Y-%m-%d')
    }
    response = requests.get(url, headers=headers, params=params)
    transactions = response.json().get('transactions')

    if not transactions:
        return pd.DataFrame()

    df = pd.DataFrame(transactions)
    df['date'] = pd.to_datetime(df['date'], format='%Y-%m-%d')
    df['amount'] = df['amount'].astype(float)
    df['exclude_from_totals'] = df['exclude_from_totals'].astype(bool)
    df['is_income'] = df['is_income'].astype(bool)
    df = df[(df["exclude_from_totals"] == False) & (df['is_income'] == False)]
    return df

def find_nearest_available_day(df, target_day):
    """
    Find the nearest available day in the dataframe to the target day.
    """
    if df.empty or 'day' not in df.columns:
        return None
    available_days = df['day'].unique()
    if not available_days.any():
        return None
    nearest_day = min(available_days, key=lambda x: abs(x - target_day))
    return nearest_day

def main():
    """
    Main function to compare spending and generate a plot.
    """
    parser = argparse.ArgumentParser(description="Compare spending month over month.")
    parser.add_argument("--date", help="The date to run the comparison for (YYYY-MM-DD). Defaults to today.", default=pd.to_datetime('today').strftime('%Y-%m-%d'))
    args = parser.parse_args()

    try:
        comparison_date = pd.to_datetime(args.date)
    except ValueError:
        print("Invalid date format. Please use YYYY-MM-DD.")
        sys.exit(1)

    start_of_this_month = comparison_date.replace(day=1)
    end_of_this_month = start_of_this_month + pd.offsets.MonthEnd(0)
    end_of_previous_month = start_of_this_month - pd.Timedelta(days=1)
    start_of_previous_month = end_of_previous_month.replace(day=1)

    # Get transactions for the entire current month for plotting
    full_current_month_df = get_transactions(start_of_this_month, end_of_this_month)
    past_df = pd.DataFrame()
    future_df = pd.DataFrame()

    if not full_current_month_df.empty:
        full_current_month_df.sort_values('date', inplace=True)
        full_current_month_df['cumulative'] = full_current_month_df['amount'].cumsum()
        full_current_month_df['day'] = full_current_month_df['date'].dt.day
        past_df = full_current_month_df[full_current_month_df['date'] <= comparison_date].copy()
        future_df = full_current_month_df[full_current_month_df['date'] > comparison_date].copy()
    else:
        print("No data this month.")

    # Get all of last month's transactions
    last_month_df = get_transactions(start_of_previous_month, end_of_previous_month)
    if last_month_df.empty:
        print("No data last month.")
    else:
        last_month_df.sort_values('date', inplace=True)
        last_month_df['cumulative'] = last_month_df['amount'].cumsum()
        last_month_df['day'] = last_month_df['date'].dt.day

    # Calculate comparison based on past transactions
    this_month_total = 0
    if not past_df.empty:
        this_month_total = past_df['cumulative'].max()

    cumulative_amount_on_equivalent_day_last_month = 0
    if not last_month_df.empty:
        equivalent_days_in_previous_month = math.ceil((comparison_date.day / comparison_date.days_in_month) * end_of_previous_month.days_in_month)
        last_month_days = end_of_previous_month.days_in_month
        if equivalent_days_in_previous_month > last_month_days:
            equivalent_days_in_previous_month = last_month_days
        
        nearest_day_last_month = find_nearest_available_day(last_month_df, equivalent_days_in_previous_month)
        
        if nearest_day_last_month:
            cumulative_amount_series = last_month_df.loc[last_month_df['day'] == nearest_day_last_month, 'cumulative'].tail(1)
            if not cumulative_amount_series.empty:
                cumulative_amount_on_equivalent_day_last_month = cumulative_amount_series.values[0]

    diff = this_month_total - cumulative_amount_on_equivalent_day_last_month
    diff_str = "more" if diff > 0 else "less"
    s = f"Spending this month: ${this_month_total:.2f}\n${abs(diff):.2f} {diff_str} than last month"
    if diff == 0:
        s = f"Spending this month: ${this_month_total:.2f}\nYou've spent the same as you did last month"
    print(s)

    # Plotting
    fig, ax = plt.subplots(figsize=(10, 6))
    fig.text(0.02, 0.78, s, transform=plt.gca().transAxes, fontsize=12, bbox=dict(facecolor='white', alpha=0.8))

    if not last_month_df.empty:
        ax.plot(last_month_df['day'], last_month_df['cumulative'], marker='o', label='Last Month', linestyle='--', color='blue')
    
    # Plot past and future spending for the current month
    if not past_df.empty:
        ax.plot(past_df['day'], past_df['cumulative'], marker='o', label='Current Month', linestyle='-', color='green')
    
    if not future_df.empty:
        # To make the line continuous, we need to include the last point of the past_df
        continuous_df = pd.concat([past_df.tail(1), future_df])
        ax.plot(continuous_df['day'], continuous_df['cumulative'], marker='o', label='Future Spending', linestyle=':', color='green', alpha=0.5)

    plt.xlabel('Day of the Month')
    plt.ylabel('Cumulative Amount Spent')
    plt.title('Comparison of Cumulative Spending This Month vs. Last Month')
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{comparison_date.strftime('%Y-%m-%d')}-cumulative_spending_comparison.png")
    plt.close()

if __name__ == "__main__":
    main()