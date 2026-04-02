"""
Earnings IV Signal Research - Phase 2B
=======================================
Pre-Publication vs Post-Publication Comparison

Test whether IV signals that may have existed in the NPS (2008) era
have been arbitraged away after publication.

Period 1 (Pre-pub):  1996-2007  (before NPS published)
Period 2 (Post-pub): 2008-2025  (after NPS published)

Author: Xuran (Jerry) Lyu
Date: April 2026
"""

import wrds
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import os
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# CONFIG
# ============================================================
# Use stocks that existed in BOTH periods
# Avoid post-IPO stocks like META (2012), TSLA (2010), etc.
TICKERS = [
    # Tech (existed pre-2000)
    'AAPL', 'MSFT', 'INTC', 'ORCL', 'CSCO', 'IBM', 'DELL', 'QCOM',
    # Financials
    'JPM', 'BAC', 'GS', 'MS', 'C', 'WFC', 'AIG',
    # Healthcare
    'JNJ', 'PFE', 'MRK', 'ABBV', 'BMY', 'AMGN',
    # Consumer
    'WMT', 'HD', 'MCD', 'KO', 'PEP', 'PG',
    # Energy / Industrial
    'XOM', 'CVX', 'GE', 'CAT', 'BA', 'MMM',
    # Telecom / Media
    'T', 'VZ', 'DIS', 'CMCSA',
]

PERIODS = {
    'pre_pub':  (1996, 2007),
    'post_pub': (2008, 2025),
}

LOOKBACK = 20
FORWARD = 5
OUTPUT_DIR = './output'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# CONNECT
# ============================================================
print("Connecting to WRDS...")
db = wrds.Connection(wrds_username='xxl993')
print("Connected.\n")

# ============================================================
# REUSE CORE FUNCTIONS (same logic as phase2)
# ============================================================
def get_secids(tickers):
    ticker_str = "','".join(tickers)
    query = f"""
        SELECT DISTINCT secid, ticker
        FROM optionm.secnmd
        WHERE ticker IN ('{ticker_str}')
    """
    df = db.raw_sql(query)
    result = df.groupby('ticker')['secid'].max().reset_index()
    print(f"Found secids for {len(result)} tickers: {result['ticker'].tolist()}")
    return result

def get_earnings_dates(tickers, start_year, end_year):
    ticker_str = "','".join(tickers)

    # Try IBES
    try:
        query = f"""
            SELECT a.ticker, a.anndats AS earnings_date,
                   a.value AS actual, b.medest
            FROM ibes.actu_epsus a
            LEFT JOIN ibes.statsumu_epsus b
                ON a.ticker = b.ticker
                AND a.pends = b.fpedats
                AND b.measure = 'EPS'
                AND b.fpi = '6'
                AND b.statpers = (
                    SELECT MAX(b2.statpers)
                    FROM ibes.statsumu_epsus b2
                    WHERE b2.ticker = a.ticker
                    AND b2.fpedats = a.pends
                    AND b2.measure = 'EPS'
                    AND b2.fpi = '6'
                    AND b2.statpers < a.anndats
                )
            WHERE a.ticker IN ('{ticker_str}')
            AND a.pdicity = 'QTR'
            AND a.measure = 'EPS'
            AND a.anndats BETWEEN '{start_year}-01-01' AND '{end_year}-12-31'
            ORDER BY a.ticker, a.anndats
        """
        df = db.raw_sql(query)
        if len(df) > 0:
            df['surprise'] = df['actual'] - df['medest']
            df['surprise_pct'] = df['surprise'] / df['medest'].abs().clip(lower=0.01) * 100
            print(f"  Got {len(df)} earnings dates from IBES ({start_year}-{end_year})")
            return df
    except Exception as e:
        print(f"  IBES failed: {e}")

    # Fallback: Compustat
    try:
        query = f"""
            SELECT a.tic AS ticker, b.rdq AS earnings_date,
                   b.epspxq AS actual, b.datadate
            FROM comp.security a
            JOIN comp.fundq b ON a.gvkey = b.gvkey
            WHERE a.tic IN ('{ticker_str}')
            AND b.rdq BETWEEN '{start_year}-01-01' AND '{end_year}-12-31'
            AND b.rdq IS NOT NULL
            ORDER BY a.tic, b.rdq
        """
        df = db.raw_sql(query)
        if len(df) > 0:
            print(f"  Got {len(df)} earnings dates from Compustat ({start_year}-{end_year})")
            return df
    except Exception as e:
        print(f"  Compustat failed: {e}")

    return pd.DataFrame()

def get_option_data(secid, ticker, year):
    table = f"optionm.opprcd{year}"
    query = f"""
        SELECT date, cp_flag, strike_price/1000.0 AS strike,
               exdate, best_bid, best_offer, volume, open_interest,
               impl_volatility, delta, vega, forward_price
        FROM {table}
        WHERE secid = {secid}
        AND impl_volatility IS NOT NULL
        AND volume > 0
        AND best_bid > 0
        AND exdate - date BETWEEN 10 AND 60
        AND ABS(delta) BETWEEN 0.2 AND 0.8
        ORDER BY date, cp_flag, strike
    """
    try:
        df = db.raw_sql(query)
        if len(df) > 0:
            df['midprice'] = (df['best_bid'] + df['best_offer']) / 2
            print(f"    {ticker} {year}: {len(df)} option records")
        return df
    except Exception as e:
        print(f"    {ticker} {year}: Error - {e}")
        return pd.DataFrame()

def get_stock_prices(secid, ticker, start_year, end_year):
    dfs = []
    for year in range(start_year, end_year + 1):
        table = f"optionm.secprd{year}"
        query = f"""
            SELECT date, close, volume AS stock_volume
            FROM {table}
            WHERE secid = {secid}
            ORDER BY date
        """
        try:
            df = db.raw_sql(query)
            dfs.append(df)
        except:
            pass

    if dfs:
        result = pd.concat(dfs, ignore_index=True)
        result['log_return'] = np.log(result['close'] / result['close'].shift(1))
        print(f"    {ticker}: {len(result)} daily price records")
        return result
    return pd.DataFrame()

def construct_atm_iv(option_df):
    if option_df.empty:
        return pd.DataFrame()

    records = []
    for date, day_df in option_df.groupby('date'):
        calls = day_df[day_df['cp_flag'] == 'C']
        puts = day_df[day_df['cp_flag'] == 'P']
        if calls.empty or puts.empty:
            continue

        calls_sorted = calls.copy()
        calls_sorted['dist_atm'] = (calls_sorted['delta'] - 0.5).abs()
        atm_call = calls_sorted.loc[calls_sorted['dist_atm'].idxmin()]

        puts_sorted = puts.copy()
        puts_sorted['dist_atm'] = (puts_sorted['delta'] + 0.5).abs()
        atm_put = puts_sorted.loc[puts_sorted['dist_atm'].idxmin()]

        total_call_vol = calls['volume'].sum()
        total_put_vol = puts['volume'].sum()

        records.append({
            'date': date,
            'atm_call_iv': atm_call['impl_volatility'],
            'atm_put_iv': atm_put['impl_volatility'],
            'atm_iv': (atm_call['impl_volatility'] + atm_put['impl_volatility']) / 2,
            'iv_skew': atm_put['impl_volatility'] - atm_call['impl_volatility'],
            'call_volume': total_call_vol,
            'put_volume': total_put_vol,
            'pc_ratio': total_put_vol / max(total_call_vol, 1),
            'total_oi': day_df['open_interest'].sum(),
            'total_volume': day_df['volume'].sum(),
        })

    return pd.DataFrame(records)

def compute_iv_signals(iv_df, earnings_idx, lookback=20):
    if earnings_idx < lookback + 5 or earnings_idx >= len(iv_df):
        return None

    window = iv_df.iloc[earnings_idx - lookback : earnings_idx]
    window = window.dropna(subset=['atm_iv'])
    if len(window) < 5:
        return None

    x = np.arange(len(window))
    slope, intercept, r_value, _, _ = stats.linregress(x, window['atm_iv'].values)

    if len(window) >= 5:
        coeffs = np.polyfit(x, window['atm_iv'].values, 2)
        iv_accel = coeffs[0] * 2
    else:
        iv_accel = np.nan

    iv_level = window['atm_iv'].iloc[-1]
    iv_change = window['atm_iv'].iloc[-1] - window['atm_iv'].iloc[0]

    skew_start = window['iv_skew'].iloc[:3].mean()
    skew_end = window['iv_skew'].iloc[-3:].mean()
    skew_change = skew_end - skew_start

    pc_start = window['pc_ratio'].iloc[:3].mean()
    pc_end = window['pc_ratio'].iloc[-3:].mean()
    pc_ratio_change = pc_end - pc_start

    if len(window) >= 15:
        recent_vol = window['total_volume'].iloc[-5:].mean()
        baseline_vol = window['total_volume'].iloc[:-5].mean()
        volume_surge = (recent_vol - baseline_vol) / max(baseline_vol, 1)
    else:
        volume_surge = np.nan

    iv_r2 = r_value ** 2

    if 'atm_call_iv' in window.columns and 'atm_put_iv' in window.columns:
        call_slope, _, _, _, _ = stats.linregress(x, window['atm_call_iv'].values)
        put_slope, _, _, _, _ = stats.linregress(x, window['atm_put_iv'].values)
        iv_speed_asym = put_slope - call_slope
    else:
        call_slope = put_slope = iv_speed_asym = np.nan

    return {
        'iv_speed': slope,
        'iv_accel': iv_accel,
        'iv_level': iv_level,
        'iv_change': iv_change,
        'skew_change': skew_change,
        'pc_ratio_change': pc_ratio_change,
        'volume_surge': volume_surge,
        'iv_r2': iv_r2,
        'call_iv_speed': call_slope,
        'put_iv_speed': put_slope,
        'iv_speed_asym': iv_speed_asym,
    }

# ============================================================
# BUILD DATASET FOR ONE PERIOD
# ============================================================
def build_period_dataset(period_name, start_year, end_year):
    print(f"\n{'#'*70}")
    print(f"# BUILDING DATASET: {period_name} ({start_year}-{end_year})")
    print(f"{'#'*70}")

    secid_df = get_secids(TICKERS)
    earnings_df = get_earnings_dates(TICKERS, start_year, end_year)

    all_records = []

    for _, row in secid_df.iterrows():
        ticker = row['ticker']
        secid = int(row['secid'])
        print(f"\n  Processing {ticker} (secid={secid})")

        stock_df = get_stock_prices(secid, ticker, start_year, end_year)
        if stock_df.empty:
            continue

        if 'ticker' in earnings_df.columns:
            ticker_earnings = earnings_df[earnings_df['ticker'] == ticker]
        else:
            ticker_earnings = pd.DataFrame()

        if ticker_earnings.empty:
            print(f"    No earnings dates for {ticker}")
            continue

        print(f"    {len(ticker_earnings)} earnings events")

        option_dfs = []
        for year in range(start_year, end_year + 1):
            odf = get_option_data(secid, ticker, year)
            if not odf.empty:
                option_dfs.append(odf)

        if not option_dfs:
            continue

        option_df = pd.concat(option_dfs, ignore_index=True)
        iv_daily = construct_atm_iv(option_df)
        if iv_daily.empty:
            continue

        print(f"    Built {len(iv_daily)} daily IV records")

        for _, earn_row in ticker_earnings.iterrows():
            earn_date = pd.Timestamp(earn_row['earnings_date'])

            iv_daily['date'] = pd.to_datetime(iv_daily['date'])
            date_diffs = (iv_daily['date'] - earn_date).abs()
            if date_diffs.min() > pd.Timedelta(days=5):
                continue

            earn_idx = date_diffs.idxmin()
            earn_idx_pos = iv_daily.index.get_loc(earn_idx)

            signals = compute_iv_signals(iv_daily, earn_idx_pos, LOOKBACK)
            if signals is None:
                continue

            stock_df['date'] = pd.to_datetime(stock_df['date'])
            stock_diffs = (stock_df['date'] - earn_date).abs()
            if stock_diffs.min() > pd.Timedelta(days=5):
                continue

            stock_earn_idx = stock_diffs.idxmin()
            stock_earn_pos = stock_df.index.get_loc(stock_earn_idx)

            if stock_earn_pos + FORWARD >= len(stock_df):
                continue

            post_1d = stock_df['log_return'].iloc[stock_earn_pos + 1]
            post_5d = stock_df['log_return'].iloc[stock_earn_pos + 1 : stock_earn_pos + FORWARD + 1].sum()

            if stock_earn_pos >= LOOKBACK:
                pre_drift = stock_df['log_return'].iloc[stock_earn_pos - LOOKBACK : stock_earn_pos].sum()
            else:
                pre_drift = np.nan

            record = {
                'ticker': ticker,
                'earnings_date': earn_date,
                'period': period_name,
                'stock_price': stock_df['close'].iloc[stock_earn_pos],
                **signals,
                'pre_drift': pre_drift,
                'post_return_1d': post_1d,
                'post_return_5d': post_5d,
            }

            if 'surprise_pct' in earn_row.index and pd.notna(earn_row.get('surprise_pct')):
                record['surprise_pct'] = earn_row['surprise_pct']
            if 'surprise' in earn_row.index and pd.notna(earn_row.get('surprise')):
                record['surprise'] = earn_row['surprise']

            all_records.append(record)

    df = pd.DataFrame(all_records)
    print(f"\n  {period_name}: {len(df)} total earnings events collected")
    return df

# ============================================================
# COMPARISON ANALYSIS
# ============================================================
def compare_periods(df):
    print("\n" + "=" * 80)
    print("COMPARISON: PRE-PUBLICATION (1996-2007) vs POST-PUBLICATION (2008-2025)")
    print("=" * 80)

    signals = ['iv_speed', 'iv_accel', 'iv_change', 'iv_level',
               'skew_change', 'pc_ratio_change', 'volume_surge',
               'iv_speed_asym', 'pre_drift']

    for period in ['pre_pub', 'post_pub']:
        sub = df[df['period'] == period]
        label = "PRE-PUB (1996-2007)" if period == 'pre_pub' else "POST-PUB (2008-2025)"

        print(f"\n{'─'*80}")
        print(f"  {label}: N = {len(sub)}")
        print(f"  Tickers: {sub['ticker'].nunique()} ({', '.join(sorted(sub['ticker'].unique()))})")
        print(f"{'─'*80}")

        print(f"\n  --- Correlations: Signal vs Post-Earnings Returns ---")
        print(f"  {'Signal':<22} {'vs 1d':>10} {'p':>8} {'vs 5d':>10} {'p':>8}")
        print(f"  {'-'*60}")

        for sig in signals:
            valid = sub[[sig, 'post_return_1d', 'post_return_5d']].dropna()
            if len(valid) < 10:
                continue
            corr_1d, p_1d = stats.pearsonr(valid[sig], valid['post_return_1d'])
            corr_5d, p_5d = stats.pearsonr(valid[sig], valid['post_return_5d'])
            star_1d = '***' if p_1d < 0.01 else '**' if p_1d < 0.05 else '*' if p_1d < 0.1 else ''
            star_5d = '***' if p_5d < 0.01 else '**' if p_5d < 0.05 else '*' if p_5d < 0.1 else ''
            print(f"  {sig:<22} {corr_1d:>8.4f}{star_1d:<2} {p_1d:>8.4f} "
                  f"{corr_5d:>8.4f}{star_5d:<2} {p_5d:>8.4f}")

        # Quintile for key signals
        for sig in ['iv_speed_asym', 'skew_change']:
            valid = sub[[sig, 'post_return_1d', 'post_return_5d']].dropna()
            if len(valid) < 15:
                continue
            n = 3 if len(valid) < 30 else 5
            label_q = 'Tercile' if n == 3 else 'Quintile'
            valid['g'] = pd.qcut(valid[sig], n, labels=False, duplicates='drop')

            print(f"\n  --- {label_q}: {sig} ---")
            print(f"  {'Group':<8} {'N':>5} {'Avg Signal':>14} {'Avg 1d':>10} {'Avg 5d':>10}")
            print(f"  {'-'*50}")
            for g in sorted(valid['g'].unique()):
                s = valid[valid['g'] == g]
                print(f"  {g:<8} {len(s):>5} {s[sig].mean():>14.6f} "
                      f"{s['post_return_1d'].mean():>10.6f} "
                      f"{s['post_return_5d'].mean():>10.6f}")

            top = valid[valid['g'] == valid['g'].max()]
            bot = valid[valid['g'] == valid['g'].min()]
            sp1 = top['post_return_1d'].mean() - bot['post_return_1d'].mean()
            sp5 = top['post_return_5d'].mean() - bot['post_return_5d'].mean()
            print(f"  {'SPREAD':<8} {'':>5} {'':>14} {sp1:>10.6f} {sp5:>10.6f}")

    # --- Direct comparison summary ---
    print(f"\n{'='*80}")
    print("SUMMARY: KEY SIGNAL COMPARISON")
    print(f"{'='*80}")
    print(f"{'Signal':<22} {'Pre-pub ρ(1d)':>15} {'Post-pub ρ(1d)':>16} {'Δρ':>10} {'Decay?':>8}")
    print(f"{'-'*72}")

    for sig in signals:
        results = {}
        for period in ['pre_pub', 'post_pub']:
            sub = df[df['period'] == period]
            valid = sub[[sig, 'post_return_1d']].dropna()
            if len(valid) >= 10:
                corr, pval = stats.pearsonr(valid[sig], valid['post_return_1d'])
                star = '***' if pval < 0.01 else '**' if pval < 0.05 else '*' if pval < 0.1 else ''
                results[period] = (corr, star)
            else:
                results[period] = (np.nan, '')

        pre_corr, pre_star = results.get('pre_pub', (np.nan, ''))
        post_corr, post_star = results.get('post_pub', (np.nan, ''))
        delta = pre_corr - post_corr if not (np.isnan(pre_corr) or np.isnan(post_corr)) else np.nan

        decay = ''
        if not np.isnan(delta):
            if abs(pre_corr) > abs(post_corr) and abs(pre_corr) > 0.05:
                decay = 'YES'
            elif abs(post_corr) > abs(pre_corr):
                decay = 'no'
            else:
                decay = '~'

        print(f"{sig:<22} {pre_corr:>12.4f}{pre_star:<3} {post_corr:>13.4f}{post_star:<3} "
              f"{delta:>10.4f} {decay:>8}")

# ============================================================
# VISUALIZATION
# ============================================================
def plot_comparison(df):
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    fig.suptitle('Pre-Publication (1996-2007) vs Post-Publication (2008-2025)\n'
                 'Did IV Signals Get Arbitraged Away?',
                 fontsize=14, fontweight='bold')

    pre = df[df['period'] == 'pre_pub']
    post = df[df['period'] == 'post_pub']

    key_signals = ['iv_speed_asym', 'skew_change', 'iv_speed']

    for i, sig in enumerate(key_signals):
        # Top row: Pre-pub scatters
        ax = axes[0, i]
        valid = pre[[sig, 'post_return_1d']].dropna()
        colors = ['#e74c3c' if x < 0 else '#2ecc71' for x in valid['post_return_1d']]
        ax.scatter(valid[sig], valid['post_return_1d'], alpha=0.4, c=colors, s=20)
        ax.axhline(0, color='gray', ls='--', alpha=0.5)
        ax.axvline(0, color='gray', ls='--', alpha=0.5)

        if len(valid) >= 10:
            corr, pval = stats.pearsonr(valid[sig], valid['post_return_1d'])
            star = '***' if pval < 0.01 else '**' if pval < 0.05 else '*' if pval < 0.1 else ''
            ax.text(0.05, 0.95, f'ρ={corr:.3f}{star}\np={pval:.3f}\nN={len(valid)}',
                    transform=ax.transAxes, fontsize=9, va='top',
                    bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

        ax.set_title(f'PRE-PUB: {sig}', fontweight='bold', color='#2c3e50')
        ax.set_ylabel('Post-Earnings 1d Return')
        ax.set_xlabel(sig)

        # Bottom row: Post-pub scatters
        ax = axes[1, i]
        valid = post[[sig, 'post_return_1d']].dropna()
        colors = ['#e74c3c' if x < 0 else '#2ecc71' for x in valid['post_return_1d']]
        ax.scatter(valid[sig], valid['post_return_1d'], alpha=0.4, c=colors, s=20)
        ax.axhline(0, color='gray', ls='--', alpha=0.5)
        ax.axvline(0, color='gray', ls='--', alpha=0.5)

        if len(valid) >= 10:
            corr, pval = stats.pearsonr(valid[sig], valid['post_return_1d'])
            star = '***' if pval < 0.01 else '**' if pval < 0.05 else '*' if pval < 0.1 else ''
            ax.text(0.05, 0.95, f'ρ={corr:.3f}{star}\np={pval:.3f}\nN={len(valid)}',
                    transform=ax.transAxes, fontsize=9, va='top',
                    bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

        ax.set_title(f'POST-PUB: {sig}', fontweight='bold', color='#7f8c8d')
        ax.set_ylabel('Post-Earnings 1d Return')
        ax.set_xlabel(sig)

    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/phase2b_pre_vs_post.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nComparison plots saved to {OUTPUT_DIR}/phase2b_pre_vs_post.png")

    # --- Quintile comparison bar chart ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('Quintile Spreads: Pre-Pub vs Post-Pub', fontsize=13, fontweight='bold')

    for idx, sig in enumerate(['iv_speed_asym', 'skew_change']):
        ax = axes[idx]
        spreads = {}

        for period, label, color in [('pre_pub', 'Pre-Pub\n(1996-2007)', '#e67e22'),
                                      ('post_pub', 'Post-Pub\n(2008-2025)', '#3498db')]:
            sub = df[df['period'] == period]
            valid = sub[[sig, 'post_return_1d']].dropna()
            if len(valid) >= 15:
                n = 3 if len(valid) < 30 else 5
                valid['g'] = pd.qcut(valid[sig], n, labels=False, duplicates='drop')
                top = valid[valid['g'] == valid['g'].max()]['post_return_1d'].mean()
                bot = valid[valid['g'] == valid['g'].min()]['post_return_1d'].mean()
                spreads[label] = top - bot
            else:
                spreads[label] = 0

        colors = ['#e67e22', '#3498db']
        bars = ax.bar(list(spreads.keys()), list(spreads.values()),
                      color=colors, alpha=0.7, edgecolor='black')
        ax.axhline(0, color='gray', ls='--', alpha=0.5)
        ax.set_ylabel('Top-Bottom Quintile Spread (1d Return)')
        ax.set_title(f'{sig}')

        for bar, val in zip(bars, spreads.values()):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                    f'{val:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/phase2b_quintile_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Quintile comparison saved to {OUTPUT_DIR}/phase2b_quintile_comparison.png")

# ============================================================
# MAIN
# ============================================================
def main():
    print("=" * 80)
    print("EARNINGS IV SIGNAL: PRE vs POST PUBLICATION COMPARISON")
    print("Testing: Were NPS (2008) signals arbitraged away?")
    print("=" * 80)

    all_dfs = []

    for period_name, (start_year, end_year) in PERIODS.items():
        period_df = build_period_dataset(period_name, start_year, end_year)
        if not period_df.empty:
            all_dfs.append(period_df)

    if not all_dfs:
        print("No data collected.")
        return

    df = pd.concat(all_dfs, ignore_index=True)

    # Save
    df.to_csv(f'{OUTPUT_DIR}/phase2b_pre_vs_post.csv', index=False)
    print(f"\nData saved: {OUTPUT_DIR}/phase2b_pre_vs_post.csv")
    print(f"Total: {len(df)} earnings events")
    print(f"  Pre-pub:  {len(df[df['period']=='pre_pub'])}")
    print(f"  Post-pub: {len(df[df['period']=='post_pub'])}")

    # Compare
    compare_periods(df)

    # Plot
    plot_comparison(df)

    print("\n" + "=" * 80)
    print("DONE. Outputs:")
    print(f"  Data:  {OUTPUT_DIR}/phase2b_pre_vs_post.csv")
    print(f"  Plots: {OUTPUT_DIR}/phase2b_pre_vs_post.png")
    print(f"         {OUTPUT_DIR}/phase2b_quintile_comparison.png")
    print("=" * 80)

if __name__ == '__main__':
    main()
