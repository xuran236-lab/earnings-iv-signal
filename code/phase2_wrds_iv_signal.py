"""
Earnings IV Signal Research - Phase 2
=====================================
Using WRDS OptionMetrics actual implied volatility data.

Hypothesis: The speed and asymmetry of IV changes before earnings
contain informed trading signals that predict post-earnings returns.

Usage:
    pip install wrds pandas numpy matplotlib scipy
    python phase2_wrds_iv_signal.py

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
TICKERS = [
    # Original 5 (mega-cap tech)
    'AAPL', 'NVDA', 'GOOG', 'MSFT', 'META',
    # Large-cap tech / semiconductors
    'AMZN', 'TSLA', 'AMD', 'INTC', 'AVGO', 'CRM', 'ORCL', 'ADBE', 'NFLX',
    # Financials
    'JPM', 'BAC', 'GS', 'MS', 'C', 'WFC',
    # Healthcare / Pharma
    'JNJ', 'UNH', 'PFE', 'ABBV', 'MRK', 'LLY',
    # Consumer / Retail
    'WMT', 'HD', 'COST', 'NKE', 'SBUX', 'MCD',
    # Energy / Industrial
    'XOM', 'CVX', 'CAT', 'BA', 'GE', 'UPS',
    # Communication / Media
    'DIS', 'CMCSA', 'T', 'VZ',
    # Other high-option-liquidity
    'PYPL', 'SQ', 'COIN', 'SNAP', 'UBER', 'ABNB',
]
START_YEAR = 2020
END_YEAR = 2025
LOOKBACK = 20       # trading days before earnings
FORWARD = 5         # trading days after earnings
OUTPUT_DIR = './output'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# STEP 1: CONNECT TO WRDS
# ============================================================
print("Connecting to WRDS...")
db = wrds.Connection(wrds_username='xxl993')
print("Connected.\n")

# ============================================================
# STEP 2: GET SECURITY IDs
# ============================================================
def get_secids(tickers):
    """Get OptionMetrics secid for each ticker."""
    ticker_str = "','".join(tickers)
    query = f"""
        SELECT DISTINCT secid, ticker
        FROM optionm.secnmd
        WHERE ticker IN ('{ticker_str}')
    """
    df = db.raw_sql(query)
    # Keep one secid per ticker (take max to get most recent)
    result = df.groupby('ticker')['secid'].max().reset_index()
    print(f"Found secids for: {result['ticker'].tolist()}")
    return result

# ============================================================
# STEP 3: GET EARNINGS DATES FROM IBES
# ============================================================
def get_earnings_dates(tickers):
    """Get earnings announcement dates from IBES."""
    ticker_str = "','".join(tickers)
    
    # Try IBES first (actual EPS + median estimate)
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
            AND a.anndats BETWEEN '{START_YEAR}-01-01' AND '{END_YEAR}-12-31'
            ORDER BY a.ticker, a.anndats
        """
        df = db.raw_sql(query)
        if len(df) > 0:
            df['surprise'] = df['actual'] - df['medest']
            df['surprise_pct'] = df['surprise'] / df['medest'].abs().clip(lower=0.01) * 100
            print(f"Got {len(df)} earnings dates from IBES")
            return df
    except Exception as e:
        print(f"IBES query failed: {e}")
    
    # Fallback: Compustat
    try:
        query = f"""
            SELECT a.tic AS ticker, b.rdq AS earnings_date,
                   b.epspxq AS actual, b.datadate
            FROM comp.security a
            JOIN comp.fundq b ON a.gvkey = b.gvkey
            WHERE a.tic IN ('{ticker_str}')
            AND b.rdq BETWEEN '{START_YEAR}-01-01' AND '{END_YEAR}-12-31'
            AND b.rdq IS NOT NULL
            ORDER BY a.tic, b.rdq
        """
        df = db.raw_sql(query)
        if len(df) > 0:
            print(f"Got {len(df)} earnings dates from Compustat")
            return df
    except Exception as e:
        print(f"Compustat query failed: {e}")
    
    print("WARNING: Could not get earnings dates from IBES or Compustat")
    return pd.DataFrame()

# ============================================================
# STEP 4: GET OPTION DATA AROUND EARNINGS
# ============================================================
def get_option_data_around_earnings(secid, ticker, earnings_dates, year):
    """
    Pull option data for a specific stock around its earnings dates.
    Focus on near-the-money options with 2-8 weeks to expiry.
    """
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
            print(f"  {ticker} {year}: {len(df)} option records")
        return df
    except Exception as e:
        print(f"  {ticker} {year}: Error - {e}")
        return pd.DataFrame()

# ============================================================
# STEP 5: GET STOCK PRICES
# ============================================================
def get_stock_prices(secid, ticker):
    """Get daily stock prices from OptionMetrics security price file."""
    dfs = []
    for year in range(START_YEAR, END_YEAR + 1):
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
        print(f"  {ticker}: {len(result)} daily price records")
        return result
    return pd.DataFrame()

# ============================================================
# STEP 6: CONSTRUCT IV SIGNALS
# ============================================================
def construct_atm_iv(option_df):
    """
    For each day, construct ATM implied volatility for calls and puts.
    ATM = closest to delta = 0.5 (call) or -0.5 (put).
    """
    if option_df.empty:
        return pd.DataFrame()
    
    records = []
    
    for date, day_df in option_df.groupby('date'):
        calls = day_df[day_df['cp_flag'] == 'C']
        puts = day_df[day_df['cp_flag'] == 'P']
        
        if calls.empty or puts.empty:
            continue
        
        # Find ATM call (delta closest to 0.5)
        calls_sorted = calls.copy()
        calls_sorted['dist_atm'] = (calls_sorted['delta'] - 0.5).abs()
        atm_call = calls_sorted.loc[calls_sorted['dist_atm'].idxmin()]
        
        # Find ATM put (delta closest to -0.5)
        puts_sorted = puts.copy()
        puts_sorted['dist_atm'] = (puts_sorted['delta'] + 0.5).abs()
        atm_put = puts_sorted.loc[puts_sorted['dist_atm'].idxmin()]
        
        # Also compute volume-weighted IV for all options
        total_call_vol = calls['volume'].sum()
        total_put_vol = puts['volume'].sum()
        
        vw_call_iv = (calls['impl_volatility'] * calls['volume']).sum() / max(total_call_vol, 1)
        vw_put_iv = (puts['impl_volatility'] * puts['volume']).sum() / max(total_put_vol, 1)
        
        records.append({
            'date': date,
            'atm_call_iv': atm_call['impl_volatility'],
            'atm_put_iv': atm_put['impl_volatility'],
            'atm_iv': (atm_call['impl_volatility'] + atm_put['impl_volatility']) / 2,
            'iv_skew': atm_put['impl_volatility'] - atm_call['impl_volatility'],
            'call_volume': total_call_vol,
            'put_volume': total_put_vol,
            'pc_ratio': total_put_vol / max(total_call_vol, 1),
            'vw_call_iv': vw_call_iv,
            'vw_put_iv': vw_put_iv,
            'vw_iv_skew': vw_put_iv - vw_call_iv,
            'total_oi': day_df['open_interest'].sum(),
            'total_volume': day_df['volume'].sum(),
        })
    
    return pd.DataFrame(records)

def compute_iv_signals(iv_df, earnings_idx, lookback=20):
    """
    Compute pre-earnings IV signals.
    
    Signals:
    1. iv_speed: Rate of ATM IV increase (slope)
    2. iv_accel: Acceleration of IV increase (curvature)
    3. iv_level: IV level just before earnings
    4. iv_change: Total IV change over lookback
    5. skew_change: Change in put-call IV skew
    6. pc_ratio_change: Change in put-call volume ratio
    7. volume_surge: Abnormal option volume
    """
    if earnings_idx < lookback + 5 or earnings_idx >= len(iv_df):
        return None
    
    window = iv_df.iloc[earnings_idx - lookback : earnings_idx]
    
    if len(window) < 5:
        return None
    
    # Remove NaN
    window = window.dropna(subset=['atm_iv'])
    if len(window) < 5:
        return None
    
    # 1. IV speed (linear slope)
    x = np.arange(len(window))
    slope, intercept, r_value, _, _ = stats.linregress(x, window['atm_iv'].values)
    iv_speed = slope
    
    # 2. IV acceleration (quadratic fit)
    if len(window) >= 5:
        coeffs = np.polyfit(x, window['atm_iv'].values, 2)
        iv_accel = coeffs[0] * 2
    else:
        iv_accel = np.nan
    
    # 3-4. IV level and change
    iv_level = window['atm_iv'].iloc[-1]
    iv_change = window['atm_iv'].iloc[-1] - window['atm_iv'].iloc[0]
    
    # 5. Skew change (put IV - call IV change)
    skew_start = window['iv_skew'].iloc[:3].mean()
    skew_end = window['iv_skew'].iloc[-3:].mean()
    skew_change = skew_end - skew_start
    
    # 6. Put-Call ratio change
    pc_start = window['pc_ratio'].iloc[:3].mean()
    pc_end = window['pc_ratio'].iloc[-3:].mean()
    pc_ratio_change = pc_end - pc_start
    
    # 7. Volume surge (last 5 days vs prior 15 days)
    if len(window) >= 15:
        recent_vol = window['total_volume'].iloc[-5:].mean()
        baseline_vol = window['total_volume'].iloc[:-5].mean()
        volume_surge = (recent_vol - baseline_vol) / max(baseline_vol, 1)
    else:
        volume_surge = np.nan
    
    # 8. IV R-squared (how linear is the IV increase?)
    iv_r2 = r_value ** 2
    
    # 9. Call IV speed vs Put IV speed (asymmetry)
    if 'atm_call_iv' in window.columns and 'atm_put_iv' in window.columns:
        call_slope, _, _, _, _ = stats.linregress(x, window['atm_call_iv'].values)
        put_slope, _, _, _, _ = stats.linregress(x, window['atm_put_iv'].values)
        iv_speed_asym = put_slope - call_slope  # Positive = puts rising faster
    else:
        call_slope = np.nan
        put_slope = np.nan
        iv_speed_asym = np.nan
    
    return {
        'iv_speed': iv_speed,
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
# STEP 7: BUILD COMPLETE DATASET
# ============================================================
def build_dataset():
    """Build the complete earnings signal dataset."""
    
    # Get secids
    secid_df = get_secids(TICKERS)
    
    # Get earnings dates
    earnings_df = get_earnings_dates(TICKERS)
    
    all_records = []
    
    for _, row in secid_df.iterrows():
        ticker = row['ticker']
        secid = int(row['secid'])
        print(f"\n{'='*50}")
        print(f"Processing {ticker} (secid={secid})")
        print(f"{'='*50}")
        
        # Get stock prices
        stock_df = get_stock_prices(secid, ticker)
        if stock_df.empty:
            continue
        
        # Get earnings dates for this ticker
        if 'ticker' in earnings_df.columns:
            ticker_earnings = earnings_df[earnings_df['ticker'] == ticker]
        else:
            ticker_earnings = pd.DataFrame()
        
        if ticker_earnings.empty:
            print(f"  No earnings dates for {ticker}")
            continue
        
        print(f"  {len(ticker_earnings)} earnings events")
        
        # Get option data year by year and combine
        option_dfs = []
        for year in range(START_YEAR, END_YEAR + 1):
            odf = get_option_data_around_earnings(secid, ticker, ticker_earnings, year)
            if not odf.empty:
                option_dfs.append(odf)
        
        if not option_dfs:
            print(f"  No option data for {ticker}")
            continue
        
        option_df = pd.concat(option_dfs, ignore_index=True)
        
        # Construct daily ATM IV series
        iv_daily = construct_atm_iv(option_df)
        if iv_daily.empty:
            continue
        
        print(f"  Built {len(iv_daily)} daily IV records")
        
        # For each earnings date, compute signals and outcomes
        for _, earn_row in ticker_earnings.iterrows():
            earn_date = pd.Timestamp(earn_row['earnings_date'])
            
            # Find closest trading day in IV data
            iv_daily['date'] = pd.to_datetime(iv_daily['date'])
            date_diffs = (iv_daily['date'] - earn_date).abs()
            if date_diffs.min() > pd.Timedelta(days=5):
                continue
            
            earn_idx = date_diffs.idxmin()
            earn_idx_pos = iv_daily.index.get_loc(earn_idx)
            
            # Compute IV signals
            signals = compute_iv_signals(iv_daily, earn_idx_pos, LOOKBACK)
            if signals is None:
                continue
            
            # Compute post-earnings return from stock data
            stock_df['date'] = pd.to_datetime(stock_df['date'])
            stock_diffs = (stock_df['date'] - earn_date).abs()
            if stock_diffs.min() > pd.Timedelta(days=5):
                continue
            
            stock_earn_idx = stock_diffs.idxmin()
            stock_earn_pos = stock_df.index.get_loc(stock_earn_idx)
            
            if stock_earn_pos + FORWARD >= len(stock_df):
                continue
            
            # Post-earnings returns
            post_1d = stock_df['log_return'].iloc[stock_earn_pos + 1]
            post_5d = stock_df['log_return'].iloc[stock_earn_pos + 1 : stock_earn_pos + FORWARD + 1].sum()
            
            # Pre-earnings drift
            if stock_earn_pos >= LOOKBACK:
                pre_drift = stock_df['log_return'].iloc[stock_earn_pos - LOOKBACK : stock_earn_pos].sum()
            else:
                pre_drift = np.nan
            
            record = {
                'ticker': ticker,
                'earnings_date': earn_date,
                'stock_price': stock_df['close'].iloc[stock_earn_pos],
                **signals,
                'pre_drift': pre_drift,
                'post_return_1d': post_1d,
                'post_return_5d': post_5d,
            }
            
            # Add earnings surprise if available
            if 'surprise_pct' in earn_row.index and pd.notna(earn_row.get('surprise_pct')):
                record['surprise_pct'] = earn_row['surprise_pct']
            if 'surprise' in earn_row.index and pd.notna(earn_row.get('surprise')):
                record['surprise'] = earn_row['surprise']
            
            all_records.append(record)
    
    return pd.DataFrame(all_records)

# ============================================================
# STEP 8: ANALYSIS
# ============================================================
def analyze(df):
    """Run the signal analysis."""
    
    print("\n" + "=" * 70)
    print("PHASE 2 ANALYSIS: IV SIGNALS → POST-EARNINGS RETURNS")
    print("=" * 70)
    print(f"Total earnings events: {len(df)}")
    print(f"Tickers: {df['ticker'].nunique()} ({', '.join(df['ticker'].unique())})")
    print(f"Date range: {df['earnings_date'].min()} to {df['earnings_date'].max()}")
    
    # --- Correlation Analysis ---
    signals = ['iv_speed', 'iv_accel', 'iv_change', 'iv_level',
               'skew_change', 'pc_ratio_change', 'volume_surge',
               'iv_speed_asym', 'pre_drift']
    outcomes = ['post_return_1d', 'post_return_5d']
    
    print("\n--- Correlation: Signals vs Post-Earnings Returns ---")
    print(f"{'Signal':<22} {'vs 1d Return':>15} {'p-value':>10} {'vs 5d Return':>15} {'p-value':>10}")
    print("-" * 72)
    
    for sig in signals:
        valid = df[[sig, 'post_return_1d', 'post_return_5d']].dropna()
        if len(valid) < 10:
            continue
        
        corr_1d, pval_1d = stats.pearsonr(valid[sig], valid['post_return_1d'])
        corr_5d, pval_5d = stats.pearsonr(valid[sig], valid['post_return_5d'])
        
        star_1d = '***' if pval_1d < 0.01 else '**' if pval_1d < 0.05 else '*' if pval_1d < 0.1 else ''
        star_5d = '***' if pval_5d < 0.01 else '**' if pval_5d < 0.05 else '*' if pval_5d < 0.1 else ''
        
        print(f"{sig:<22} {corr_1d:>12.4f}{star_1d:<3} {pval_1d:>10.4f} "
              f"{corr_5d:>12.4f}{star_5d:<3} {pval_5d:>10.4f}")
    
    # --- Quintile Analysis ---
    for sig in ['iv_speed', 'iv_speed_asym', 'skew_change', 'pre_drift']:
        valid = df[[sig, 'post_return_1d', 'post_return_5d']].dropna()
        if len(valid) < 15:
            continue
        
        n_groups = 3 if len(valid) < 30 else 5
        label = 'Tercile' if n_groups == 3 else 'Quintile'
        
        valid['group'] = pd.qcut(valid[sig], n_groups, labels=False, duplicates='drop')
        
        print(f"\n--- {label} Analysis: {sig} ---")
        print(f"{'Group':<8} {'N':>5} {'Avg Signal':>14} {'Avg 1d Ret':>14} {'Avg 5d Ret':>14}")
        print("-" * 60)
        
        for g in sorted(valid['group'].unique()):
            sub = valid[valid['group'] == g]
            print(f"{g:<8} {len(sub):>5} {sub[sig].mean():>14.6f} "
                  f"{sub['post_return_1d'].mean():>14.6f} "
                  f"{sub['post_return_5d'].mean():>14.6f}")
        
        top = valid[valid['group'] == valid['group'].max()]
        bot = valid[valid['group'] == valid['group'].min()]
        spread_1d = top['post_return_1d'].mean() - bot['post_return_1d'].mean()
        spread_5d = top['post_return_5d'].mean() - bot['post_return_5d'].mean()
        print(f"{'SPREAD':<8} {'':>5} {'':>14} {spread_1d:>14.6f} {spread_5d:>14.6f}")
    
    # --- Earnings Surprise Interaction ---
    if 'surprise_pct' in df.columns:
        valid = df[['iv_speed_asym', 'surprise_pct', 'post_return_1d']].dropna()
        if len(valid) > 10:
            print(f"\n--- IV Speed Asymmetry vs Earnings Surprise ---")
            corr, pval = stats.pearsonr(valid['iv_speed_asym'], valid['surprise_pct'])
            print(f"  Corr(iv_speed_asym, surprise_pct) = {corr:.4f} (p={pval:.4f})")
            print(f"  N = {len(valid)}")

# ============================================================
# STEP 9: VISUALIZATION
# ============================================================
def plot_results(df):
    """Generate analysis plots."""
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    fig.suptitle('Phase 2: IV Signal Analysis (OptionMetrics Data)', 
                 fontsize=14, fontweight='bold')
    
    # 1. IV Speed vs Post-Earnings Return
    ax = axes[0, 0]
    valid = df[['iv_speed', 'post_return_1d']].dropna()
    colors = ['#e74c3c' if x < 0 else '#2ecc71' for x in valid['post_return_1d']]
    ax.scatter(valid['iv_speed'], valid['post_return_1d'], alpha=0.5, c=colors, s=25)
    ax.axhline(0, color='gray', ls='--', alpha=0.5)
    ax.axvline(0, color='gray', ls='--', alpha=0.5)
    ax.set_xlabel('IV Speed (ATM IV slope before earnings)')
    ax.set_ylabel('Post-Earnings 1d Return')
    ax.set_title('IV Speed Signal')
    corr = valid['iv_speed'].corr(valid['post_return_1d'])
    ax.text(0.05, 0.95, f'ρ = {corr:.3f}', transform=ax.transAxes, fontsize=10,
            va='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # 2. IV Speed Asymmetry vs Post-Earnings Return
    ax = axes[0, 1]
    valid = df[['iv_speed_asym', 'post_return_1d']].dropna()
    colors = ['#e74c3c' if x < 0 else '#2ecc71' for x in valid['post_return_1d']]
    ax.scatter(valid['iv_speed_asym'], valid['post_return_1d'], alpha=0.5, c=colors, s=25)
    ax.axhline(0, color='gray', ls='--', alpha=0.5)
    ax.axvline(0, color='gray', ls='--', alpha=0.5)
    ax.set_xlabel('IV Speed Asymmetry (put slope - call slope)')
    ax.set_ylabel('Post-Earnings 1d Return')
    ax.set_title('Call/Put IV Asymmetry Signal')
    corr = valid['iv_speed_asym'].corr(valid['post_return_1d'])
    ax.text(0.05, 0.95, f'ρ = {corr:.3f}', transform=ax.transAxes, fontsize=10,
            va='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # 3. Skew Change vs Post-Earnings Return
    ax = axes[0, 2]
    valid = df[['skew_change', 'post_return_1d']].dropna()
    colors = ['#e74c3c' if x < 0 else '#2ecc71' for x in valid['post_return_1d']]
    ax.scatter(valid['skew_change'], valid['post_return_1d'], alpha=0.5, c=colors, s=25)
    ax.axhline(0, color='gray', ls='--', alpha=0.5)
    ax.axvline(0, color='gray', ls='--', alpha=0.5)
    ax.set_xlabel('IV Skew Change (put IV - call IV change)')
    ax.set_ylabel('Post-Earnings 1d Return')
    ax.set_title('Skew Change Signal')
    corr = valid['skew_change'].corr(valid['post_return_1d'])
    ax.text(0.05, 0.95, f'ρ = {corr:.3f}', transform=ax.transAxes, fontsize=10,
            va='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # 4. Quintile bar chart - iv_speed_asym
    ax = axes[1, 0]
    valid = df[['iv_speed_asym', 'post_return_1d']].dropna()
    if len(valid) >= 15:
        n = 3 if len(valid) < 30 else 5
        valid['g'] = pd.qcut(valid['iv_speed_asym'], n, labels=False, duplicates='drop')
        gm = valid.groupby('g')['post_return_1d'].mean()
        colors = ['#e74c3c' if x < 0 else '#2ecc71' for x in gm]
        ax.bar(gm.index, gm.values, color=colors, alpha=0.7, edgecolor='black')
        ax.axhline(0, color='gray', ls='--', alpha=0.5)
        ax.set_xlabel(f'IV Speed Asymmetry {"Tercile" if n==3 else "Quintile"}')
        ax.set_ylabel('Avg Post-Earnings 1d Return')
        ax.set_title('IV Asymmetry → Returns')
    
    # 5. Per-ticker summary
    ax = axes[1, 1]
    ticker_stats = df.groupby('ticker').agg(
        n=('post_return_1d', 'count'),
        avg_1d=('post_return_1d', 'mean'),
        std_1d=('post_return_1d', 'std')
    ).reset_index()
    colors = ['#e74c3c' if x < 0 else '#2ecc71' for x in ticker_stats['avg_1d']]
    ax.bar(ticker_stats['ticker'], ticker_stats['avg_1d'], 
           yerr=ticker_stats['std_1d']/np.sqrt(ticker_stats['n']),
           color=colors, alpha=0.7, edgecolor='black', capsize=3)
    ax.axhline(0, color='gray', ls='--', alpha=0.5)
    ax.set_ylabel('Avg Post-Earnings 1d Return')
    ax.set_title('Returns by Ticker')
    
    # 6. IV path around earnings (event study)
    ax = axes[1, 2]
    # Normalize IV path for each event
    window = 10
    paths = []
    for _, row in df.iterrows():
        # We don't have the full IV path stored, so skip this for now
        pass
    ax.set_title('(Event study: run separately)')
    ax.text(0.5, 0.5, 'See event_study.py\nfor IV path analysis', 
            transform=ax.transAxes, ha='center', va='center', fontsize=11)
    
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/phase2_iv_signals.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nPlots saved to {OUTPUT_DIR}/phase2_iv_signals.png")

# ============================================================
# MAIN
# ============================================================
def main():
    print("=" * 70)
    print("EARNINGS IV SIGNAL RESEARCH - PHASE 2")
    print("Using WRDS OptionMetrics Implied Volatility Data")
    print("=" * 70)
    
    # Build dataset
    df = build_dataset()
    
    if df.empty:
        print("\nNo data collected. Check WRDS connection and data availability.")
        return
    
    # Save raw data
    df.to_csv(f'{OUTPUT_DIR}/phase2_earnings_signals.csv', index=False)
    print(f"\nRaw data saved to {OUTPUT_DIR}/phase2_earnings_signals.csv")
    print(f"Total records: {len(df)}")
    
    # Run analysis
    analyze(df)
    
    # Generate plots
    plot_results(df)
    
    # Print summary
    print("\n" + "=" * 70)
    print("DONE. Key outputs:")
    print(f"  Data: {OUTPUT_DIR}/phase2_earnings_signals.csv")
    print(f"  Plots: {OUTPUT_DIR}/phase2_iv_signals.png")
    print("=" * 70)

if __name__ == '__main__':
    main()
