"""
Event Study: Impact of the Russia-Ukraine War on ATX-Listed Stocks
==================================================================

This script downloads daily stock price data from Yahoo Finance,
performs an event study analysis, and generates all figures and tables
used in the term paper.

Requirements:
    pip install yfinance pandas numpy matplotlib seaborn
    or alternatively pip3 with an evenv

Data source: Yahoo Finance (https://finance.yahoo.com)
    Tickers: ^ATX, ^GDAXI, ^STOXX50E, RBI.VI, OMV.VI, VER.VI, EBS.VI
"""

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from numpy.linalg import lstsq
from datetime import datetime
import warnings
import os

warnings.filterwarnings('ignore')
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("Set2")

# Create output directory
OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Install dependencies if not already present
import subprocess
import sys

def install_dependencies():
    dependencies = ['yfinance', 'pandas', 'numpy', 'matplotlib', 'seaborn']
    for dep in dependencies:
        try:
            if dep == 'seaborn':
                __import__('seaborn')
            else:
                __import__(dep)
        except ImportError:
            print(f"Installing {dep}...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", dep])

install_dependencies()


# ============================================================
# 1. DATA DOWNLOAD
# ============================================================
def download_data():
    """Download daily closing prices from Yahoo Finance."""
    tickers = {
        '^ATX': 'ATX',
        '^GDAXI': 'DAX',
        '^STOXX50E': 'EURO_STOXX_50',
        'RBI.VI': 'Raiffeisen',
        'OMV.VI': 'OMV',
        'VER.VI': 'Verbund',
        'EBS.VI': 'Erste_Group'
    }

    start = '2021-01-01'
    end = '2023-06-30'

    all_data = {}
    for ticker, name in tickers.items():
        print(f"Downloading {name} ({ticker})...")
        data = yf.download(ticker, start=start, end=end, progress=False)
        if len(data) > 0:
            if isinstance(data.columns, pd.MultiIndex):
                data.columns = data.columns.get_level_values(0)
            all_data[name] = data['Close']
            print(f"  -> {len(data)} observations downloaded")
        else:
            print(f"  -> WARNING: No data for {name}")

    df = pd.DataFrame(all_data)
    df.index.name = 'Date'
    df = df.dropna(how='all')

    # Save raw data
    df.to_csv(os.path.join(OUTPUT_DIR, 'stock_data.csv'))
    print(f"\nDataset: {df.shape[0]} trading days, {df.shape[1]} series")
    print(f"Period: {df.index[0].date()} to {df.index[-1].date()}")

    return df


# ============================================================
# 2. COMPUTE LOG RETURNS
# ============================================================
def compute_returns(df):
    """Compute daily log returns."""
    returns = np.log(df / df.shift(1)).dropna()

    print("\n" + "=" * 60)
    print("DESCRIPTIVE STATISTICS: Daily Log Returns")
    print("=" * 60)
    desc = returns.describe().round(4)
    print(desc)

    return returns


# ============================================================
# 3. EVENT STUDY: Market Model
# ============================================================
def run_event_study(returns, benchmark='DAX'):
    """
    Run event study for all stocks using the market model.

    Parameters:
        returns: DataFrame of daily log returns
        benchmark: column name for market benchmark

    Returns:
        Dictionary of results for each stock
    """
    event_date = pd.Timestamp('2022-02-24')
    event_idx = returns.index.get_indexer([event_date], method='nearest')[0]

    # Windows
    event_window_pre = 10   # days before event
    event_window_post = 30  # days after event
    estimation_length = 120 # estimation window length
    buffer = 10             # gap between estimation and event windows

    est_end = event_idx - event_window_pre - buffer
    est_start = est_end - estimation_length

    estimation_window = returns.iloc[est_start:est_end]
    event_window = returns.iloc[event_idx - event_window_pre : event_idx + event_window_post + 1]

    print(f"\n{'=' * 60}")
    print(f"EVENT STUDY CONFIGURATION")
    print(f"{'=' * 60}")
    print(f"Event date:        {event_date.date()}")
    print(f"Benchmark:         {benchmark}")
    print(f"Estimation window: {estimation_window.index[0].date()} to {estimation_window.index[-1].date()} ({len(estimation_window)} days)")
    print(f"Event window:      {event_window.index[0].date()} to {event_window.index[-1].date()} ({len(event_window)} days)")

    # Estimation: OLS market model
    X_est = np.column_stack([np.ones(len(estimation_window)), estimation_window[benchmark].values])

    # Stocks to analyze
    stocks = [c for c in returns.columns if c != benchmark and c != 'EURO_STOXX_50']
    results = {}

    for stock in stocks:
        y_est = estimation_window[stock].values
        coeffs, _, _, _ = lstsq(X_est, y_est, rcond=None)
        alpha, beta = coeffs
        sigma = np.std(y_est - (alpha + beta * estimation_window[benchmark].values))

        # Abnormal returns in event window
        expected = alpha + beta * event_window[benchmark].values
        ar = event_window[stock].values - expected
        car = np.cumsum(ar)

        # Event days
        event_days = np.arange(-event_window_pre, event_window_post + 1)[:len(ar)]

        # T-statistics for CAR at key windows
        t_stats = {}
        for end_day in [0, 1, 5, 10, 20, 30]:
            idx = end_day + event_window_pre
            if idx < len(car):
                n_days = end_day + event_window_pre + 1
                t_stats[end_day] = car[idx] / (sigma * np.sqrt(n_days))

        results[stock] = {
            'alpha': alpha,
            'beta': beta,
            'sigma': sigma,
            'AR': ar,
            'CAR': car,
            'event_days': event_days,
            'dates': event_window.index[:len(event_days)],
            'AR_event_day': ar[event_window_pre],
            'CAR_windows': {d: car[d + event_window_pre] for d in [0, 1, 5, 10, 20, 30] if d + event_window_pre < len(car)},
            't_stats': t_stats
        }

    # Print results
    print(f"\n{'=' * 60}")
    print(f"MARKET MODEL PARAMETERS")
    print(f"{'=' * 60}")
    print(f"{'Stock':<15} {'Alpha':>10} {'Beta':>10} {'Sigma':>10}")
    print("-" * 50)
    for stock, res in results.items():
        print(f"{stock:<15} {res['alpha']:>10.6f} {res['beta']:>10.4f} {res['sigma']:>10.6f}")

    print(f"\n{'=' * 60}")
    print(f"ABNORMAL RETURNS ON EVENT DAY (Feb 24, 2022)")
    print(f"{'=' * 60}")
    for stock, res in results.items():
        print(f"{stock:<15}: AR = {res['AR_event_day']*100:>8.2f}%")

    print(f"\n{'=' * 60}")
    print(f"CUMULATIVE ABNORMAL RETURNS BY WINDOW")
    print(f"{'=' * 60}")
    print(f"{'Stock':<15} {'CAR[0,0]':>10} {'CAR[0,+5]':>11} {'CAR[0,+10]':>12} {'CAR[0,+30]':>12}")
    print("-" * 65)
    for stock, res in results.items():
        cw = res['CAR_windows']
        print(f"{stock:<15} {cw.get(0,0)*100:>9.2f}% {cw.get(5,0)*100:>10.2f}% {cw.get(10,0)*100:>11.2f}% {cw.get(30,0)*100:>11.2f}%")

    print(f"\n{'=' * 60}")
    print(f"T-STATISTICS FOR CAR")
    print(f"{'=' * 60}")
    print(f"{'Stock':<15} {'t[0,0]':>8} {'t[0,+5]':>9} {'t[0,+10]':>10} {'t[0,+30]':>10}")
    print("-" * 55)
    for stock, res in results.items():
        ts = res['t_stats']
        sig = lambda t: '***' if abs(t) > 2.576 else '**' if abs(t) > 1.96 else '*' if abs(t) > 1.645 else ''
        print(f"{stock:<15} {ts.get(0,0):>7.3f}{sig(ts.get(0,0)):1s} {ts.get(5,0):>7.3f}{sig(ts.get(5,0)):1s} {ts.get(10,0):>8.3f}{sig(ts.get(10,0)):1s} {ts.get(30,0):>8.3f}{sig(ts.get(30,0)):1s}")

    return results


# ============================================================
# 4. REGRESSION: Post-War Dummy
# ============================================================
def run_regression(returns, benchmark='DAX'):
    """
    OLS regression: R_ATX = b0 + b1*R_DAX + b2*PostWar + epsilon
    """
    event_date = pd.Timestamp('2022-02-24')

    y = returns['ATX'].values
    X = np.column_stack([
        np.ones(len(returns)),
        returns[benchmark].values,
        (returns.index >= event_date).astype(float)
    ])

    # OLS
    coeffs, _, _, _ = lstsq(X, y, rcond=None)
    y_hat = X @ coeffs
    resid = y - y_hat
    n, k = len(y), X.shape[1]
    s2 = np.sum(resid**2) / (n - k)
    var_beta = s2 * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(var_beta))
    t_stats = coeffs / se
    r2 = 1 - np.sum(resid**2) / np.sum((y - y.mean())**2)

    print(f"\n{'=' * 60}")
    print(f"OLS REGRESSION: R_ATX = b0 + b1*R_DAX + b2*PostWar + e")
    print(f"{'=' * 60}")

    var_names = ['Constant', 'DAX_Return', 'Post_War_Dummy']
    print(f"\n{'Variable':<20} {'Coef':>10} {'Std Err':>10} {'t-stat':>10} {'Sig':>6}")
    print("-" * 58)
    for name, coef, stderr, t in zip(var_names, coeffs, se, t_stats):
        sig = '***' if abs(t) > 2.576 else '**' if abs(t) > 1.96 else '*' if abs(t) > 1.645 else ''
        print(f"{name:<20} {coef:>10.6f} {stderr:>10.6f} {t:>10.3f} {sig:>6}")

    print(f"\nR-squared:          {r2:.4f}")
    print(f"N observations:     {n}")
    print(f"Residual std error: {np.sqrt(s2):.6f}")

    return {
        'coeffs': coeffs, 'se': se, 't_stats': t_stats,
        'r_squared': r2, 'n': n
    }


# ============================================================
# 5. GENERATE FIGURES
# ============================================================
def generate_figures(df, returns, event_results):
    """Generate all figures for the paper."""
    event_date = pd.Timestamp('2022-02-24')

    # FIGURE 1: Normalized price evolution
    fig, ax = plt.subplots(figsize=(10, 5))
    normalized = df / df.iloc[0] * 100
    for col in ['ATX', 'DAX', 'EURO_STOXX_50']:
        label = col.replace('_', ' ')
        ax.plot(normalized.index, normalized[col], label=label, linewidth=1.5)
    ax.axvline(x=event_date, color='red', linestyle='--', alpha=0.8,
               label='Russia-Ukraine War (Feb 24, 2022)')
    ax.set_ylabel('Normalized Price (Jan 4, 2021 = 100)')
    ax.set_title('ATX vs. European Benchmarks (Jan 2021 - Jun 2023)')
    ax.legend(fontsize=9, loc='upper left')
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'fig1_price_evolution.png'), dpi=200, bbox_inches='tight')
    plt.close()
    print("Saved fig1_price_evolution.png")

    # FIGURE 2: Cumulative Abnormal Returns
    fig, ax = plt.subplots(figsize=(10, 5))
    for stock, res in event_results.items():
        style = '-o' if stock == 'ATX' else '--'
        ms = 3 if stock == 'ATX' else 2
        lw = 1.5 if stock == 'ATX' else 1.2
        ax.plot(res['event_days'], res['CAR'][:len(res['event_days'])] * 100,
                style, markersize=ms, linewidth=lw, label=stock)
    ax.axvline(x=0, color='red', linestyle='--', alpha=0.8, label='Event Day')
    ax.axhline(y=0, color='grey', linestyle='-', alpha=0.3)
    ax.set_xlabel('Event Day (0 = Feb 24, 2022)')
    ax.set_ylabel('Cumulative Abnormal Return (%)')
    ax.set_title('Cumulative Abnormal Returns Around Russia-Ukraine War')
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'fig2_car.png'), dpi=200, bbox_inches='tight')
    plt.close()
    print("Saved fig2_car.png")

    # FIGURE 3: Event-day abnormal returns (bar chart)
    fig, ax = plt.subplots(figsize=(8, 5))
    stocks = list(event_results.keys())
    ar_vals = [event_results[s]['AR_event_day'] * 100 for s in stocks]
    colors = ['#2E86C1' if v > -10 else '#E74C3C' for v in ar_vals]
    bars = ax.bar(stocks, ar_vals, color=colors, edgecolor='white', linewidth=0.5)
    ax.set_ylabel('Abnormal Return (%)')
    ax.set_title('Abnormal Returns on February 24, 2022 (Event Day)')
    ax.axhline(y=0, color='black', linewidth=0.5)
    for bar, val in zip(bars, ar_vals):
        y_pos = bar.get_height() - 1.5 if val < -5 else bar.get_height() + 0.5
        ax.text(bar.get_x() + bar.get_width()/2., y_pos,
                f'{val:.1f}%', ha='center', va='top', fontweight='bold',
                fontsize=10, color='white' if val < -5 else 'black')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'fig3_event_day_ar.png'), dpi=200, bbox_inches='tight')
    plt.close()
    print("Saved fig3_event_day_ar.png")

    # FIGURE 4: Daily returns with volatility clustering
    fig, ax = plt.subplots(figsize=(10, 4))
    atx_ret = returns['ATX'] * 100
    ax.bar(atx_ret.index, atx_ret, width=1,
           color=np.where(atx_ret >= 0, '#2ECC71', '#E74C3C'), alpha=0.7)
    ax.axvline(x=event_date, color='black', linestyle='--', alpha=0.8)
    ax.set_ylabel('Daily Return (%)')
    ax.set_title('ATX Daily Returns (Jan 2021 - Jun 2023)')
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'fig4_daily_returns.png'), dpi=200, bbox_inches='tight')
    plt.close()
    print("Saved fig4_daily_returns.png")


# ============================================================
# MAIN EXECUTION
# ============================================================
if __name__ == "__main__":
    print("=" * 60)
    print("EVENT STUDY: Russia-Ukraine War Impact on ATX Stocks")
    print("=" * 60)

    # Step 1: Download data
    print("\n--- Step 1: Downloading data from Yahoo Finance ---")
    df = download_data()

    # Step 2: Compute returns
    print("\n--- Step 2: Computing log returns ---")
    returns = compute_returns(df)

    # Step 3: Event study
    print("\n--- Step 3: Running event study ---")
    event_results = run_event_study(returns, benchmark='DAX')

    # Step 4: Regression analysis
    print("\n--- Step 4: Running regression analysis ---")
    reg_results = run_regression(returns, benchmark='DAX')

    # Step 5: Generate figures
    print("\n--- Step 5: Generating figures ---")
    generate_figures(df, returns, event_results)

    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETE!")
    print(f"All outputs saved to '{OUTPUT_DIR}/' directory.")
    print("=" * 60)
