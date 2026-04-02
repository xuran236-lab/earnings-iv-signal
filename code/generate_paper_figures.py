"""
Generate additional figures for the paper.
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import matplotlib
matplotlib.rcParams['font.family'] = 'serif'
matplotlib.rcParams['font.size'] = 11

OUTPUT = './output'

# Load data
df = pd.read_csv(f'{OUTPUT}/phase2b_pre_vs_post.csv')
pre = df[df['period'] == 'pre_pub']
post = df[df['period'] == 'post_pub']

print(f"Total: {len(df)} | Pre: {len(pre)} | Post: {len(post)}")

# ============================================================
# Figure 1: Sample Distribution
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

# 1a: Events per year
df['year'] = pd.to_datetime(df['earnings_date']).dt.year
year_counts = df.groupby(['year', 'period']).size().unstack(fill_value=0)
year_counts.plot(kind='bar', ax=axes[0], color=['#e67e22', '#3498db'], alpha=0.8, width=0.8)
axes[0].set_title('(a) Earnings Events by Year', fontweight='bold')
axes[0].set_ylabel('Number of Events')
axes[0].set_xlabel('')
axes[0].legend(['Pre-Publication', 'Post-Publication'], fontsize=9)
axes[0].tick_params(axis='x', rotation=45, labelsize=8)

# 1b: Events per ticker (top 15)
ticker_counts = df.groupby('ticker').size().sort_values(ascending=False).head(15)
colors = ['#e67e22' if t in pre['ticker'].unique() else '#3498db' for t in ticker_counts.index]
axes[1].barh(range(len(ticker_counts)), ticker_counts.values, color='#34495e', alpha=0.7)
axes[1].set_yticks(range(len(ticker_counts)))
axes[1].set_yticklabels(ticker_counts.index, fontsize=9)
axes[1].set_title('(b) Events by Ticker (Top 15)', fontweight='bold')
axes[1].set_xlabel('Number of Events')
axes[1].invert_yaxis()

# 1c: Distribution of post-earnings 1d returns
axes[2].hist(pre['post_return_1d'].dropna(), bins=40, alpha=0.6, color='#e67e22',
             label=f'Pre-pub (μ={pre["post_return_1d"].mean():.4f})', density=True)
axes[2].hist(post['post_return_1d'].dropna(), bins=40, alpha=0.6, color='#3498db',
             label=f'Post-pub (μ={post["post_return_1d"].mean():.4f})', density=True)
axes[2].axvline(0, color='black', ls='--', alpha=0.5)
axes[2].set_title('(c) Post-Earnings 1d Return Distribution', fontweight='bold')
axes[2].set_xlabel('Log Return')
axes[2].set_ylabel('Density')
axes[2].legend(fontsize=9)

plt.tight_layout()
plt.savefig(f'{OUTPUT}/fig1_sample.png', dpi=200, bbox_inches='tight')
plt.close()
print("Saved fig1_sample.png")

# ============================================================
# Figure 2: Pre-pub vs Post-pub Signal Correlations (already have)
# ============================================================
# Reuse phase2b_pre_vs_post.png

# ============================================================
# Figure 3: Detailed Quintile Analysis
# ============================================================
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle('Quintile Analysis: Pre-Publication vs Post-Publication',
             fontsize=14, fontweight='bold', y=1.02)

key_signals = ['iv_speed_asym', 'skew_change', 'iv_speed']

for col, sig in enumerate(key_signals):
    for row, (period, period_label, color) in enumerate([
        ('pre_pub', 'Pre-Publication (1996-2007)', '#e67e22'),
        ('post_pub', 'Post-Publication (2008-2025)', '#3498db')
    ]):
        ax = axes[row, col]
        sub = df[df['period'] == period]
        valid = sub[[sig, 'post_return_1d', 'post_return_5d']].dropna()

        if len(valid) < 15:
            ax.text(0.5, 0.5, 'Insufficient data', ha='center', va='center',
                    transform=ax.transAxes)
            continue

        n = 5 if len(valid) >= 30 else 3
        valid['g'] = pd.qcut(valid[sig], n, labels=False, duplicates='drop')

        gm_1d = valid.groupby('g')['post_return_1d'].mean()
        gm_5d = valid.groupby('g')['post_return_5d'].mean()
        gse_1d = valid.groupby('g')['post_return_1d'].apply(lambda x: x.std()/np.sqrt(len(x)))

        x = np.arange(len(gm_1d))
        width = 0.35
        bars1 = ax.bar(x - width/2, gm_1d.values, width, label='1d Return',
                        color=color, alpha=0.7, edgecolor='black', linewidth=0.5)
        bars2 = ax.bar(x + width/2, gm_5d.values, width, label='5d Return',
                        color=color, alpha=0.35, edgecolor='black', linewidth=0.5)

        # Error bars for 1d
        ax.errorbar(x - width/2, gm_1d.values, yerr=gse_1d.values,
                     fmt='none', color='black', capsize=3, linewidth=0.8)

        ax.axhline(0, color='gray', ls='--', alpha=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels([f'Q{i+1}' for i in x])
        ax.set_ylabel('Avg Return')
        ax.set_title(f'{period_label}\n{sig}', fontsize=10, fontweight='bold')
        if col == 0 and row == 0:
            ax.legend(fontsize=8)

        # Add spread annotation
        spread = gm_1d.iloc[-1] - gm_1d.iloc[0]
        ax.text(0.95, 0.95, f'Spread: {spread:.4f}',
                transform=ax.transAxes, ha='right', va='top', fontsize=8,
                bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.8))

plt.tight_layout()
plt.savefig(f'{OUTPUT}/fig3_quintiles.png', dpi=200, bbox_inches='tight')
plt.close()
print("Saved fig3_quintiles.png")

# ============================================================
# Figure 4: Correlation Heatmap
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

signals = ['iv_speed', 'iv_accel', 'iv_change', 'iv_level',
           'skew_change', 'pc_ratio_change', 'volume_surge',
           'iv_speed_asym', 'pre_drift']
outcomes = ['post_return_1d', 'post_return_5d']

for idx, (period, label, cmap) in enumerate([
    ('pre_pub', 'Pre-Publication (1996-2007)', 'RdYlGn'),
    ('post_pub', 'Post-Publication (2008-2025)', 'RdYlGn')
]):
    ax = axes[idx]
    sub = df[df['period'] == period]

    corr_matrix = np.zeros((len(signals), len(outcomes)))
    pval_matrix = np.zeros((len(signals), len(outcomes)))

    for i, sig in enumerate(signals):
        for j, out in enumerate(outcomes):
            valid = sub[[sig, out]].dropna()
            if len(valid) >= 10:
                corr, pval = stats.pearsonr(valid[sig], valid[out])
                corr_matrix[i, j] = corr
                pval_matrix[i, j] = pval

    im = ax.imshow(corr_matrix, cmap=cmap, aspect='auto', vmin=-0.15, vmax=0.15)
    ax.set_xticks(range(len(outcomes)))
    ax.set_xticklabels(['1d Return', '5d Return'], fontsize=9)
    ax.set_yticks(range(len(signals)))
    ax.set_yticklabels(signals, fontsize=9)
    ax.set_title(f'{label}\n(N={len(sub)})', fontweight='bold', fontsize=10)

    # Annotate with correlation and stars
    for i in range(len(signals)):
        for j in range(len(outcomes)):
            c = corr_matrix[i, j]
            p = pval_matrix[i, j]
            star = '***' if p < 0.01 else '**' if p < 0.05 else '*' if p < 0.1 else ''
            text_color = 'white' if abs(c) > 0.08 else 'black'
            ax.text(j, i, f'{c:.3f}{star}', ha='center', va='center',
                    fontsize=8, color=text_color, fontweight='bold')

    plt.colorbar(im, ax=ax, shrink=0.8, label='Pearson ρ')

plt.tight_layout()
plt.savefig(f'{OUTPUT}/fig4_heatmap.png', dpi=200, bbox_inches='tight')
plt.close()
print("Saved fig4_heatmap.png")

# ============================================================
# Figure 5: Signal Decay Over Time (rolling window)
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

df['year'] = pd.to_datetime(df['earnings_date']).dt.year

for idx, sig in enumerate(['iv_speed_asym', 'skew_change']):
    ax = axes[idx]
    years = sorted(df['year'].unique())

    rolling_corrs = []
    rolling_years = []
    rolling_ns = []

    # Use 5-year rolling windows
    for y in range(min(years) + 4, max(years) + 1):
        window = df[(df['year'] >= y - 4) & (df['year'] <= y)]
        valid = window[[sig, 'post_return_1d']].dropna()
        if len(valid) >= 20:
            corr, pval = stats.pearsonr(valid[sig], valid['post_return_1d'])
            rolling_corrs.append(corr)
            rolling_years.append(y)
            rolling_ns.append(len(valid))

    ax.plot(rolling_years, rolling_corrs, 'o-', color='#2c3e50', linewidth=2, markersize=5)
    ax.fill_between(rolling_years, rolling_corrs, 0, alpha=0.15, color='#3498db')
    ax.axhline(0, color='gray', ls='--', alpha=0.5)
    ax.axvline(2008, color='red', ls='--', alpha=0.7, linewidth=2, label='NPS Publication (2008)')
    ax.set_xlabel('End Year of 5-Year Window')
    ax.set_ylabel('Pearson ρ (signal vs 1d return)')
    ax.set_title(f'Rolling 5-Year Correlation: {sig}', fontweight='bold')
    ax.legend(fontsize=9)

    # Add N annotations
    for i in range(0, len(rolling_years), 3):
        ax.annotate(f'N={rolling_ns[i]}', (rolling_years[i], rolling_corrs[i]),
                    textcoords="offset points", xytext=(0, 10), fontsize=7, ha='center')

plt.tight_layout()
plt.savefig(f'{OUTPUT}/fig5_rolling.png', dpi=200, bbox_inches='tight')
plt.close()
print("Saved fig5_rolling.png")

# ============================================================
# Figure 6: IV Level Around Earnings (Descriptive)
# ============================================================
fig, ax = plt.subplots(1, 1, figsize=(8, 5))

for period, label, color in [('pre_pub', 'Pre-pub (1996-2007)', '#e67e22'),
                               ('post_pub', 'Post-pub (2008-2025)', '#3498db')]:
    sub = df[df['period'] == period]
    ax.hist(sub['iv_level'].dropna(), bins=40, alpha=0.5, color=color,
            label=f'{label} (μ={sub["iv_level"].mean():.3f})', density=True)

ax.set_xlabel('ATM Implied Volatility (Pre-Earnings Level)')
ax.set_ylabel('Density')
ax.set_title('Distribution of Pre-Earnings IV Level by Period', fontweight='bold')
ax.legend()
plt.tight_layout()
plt.savefig(f'{OUTPUT}/fig6_iv_level.png', dpi=200, bbox_inches='tight')
plt.close()
print("Saved fig6_iv_level.png")

# ============================================================
# Print summary stats for paper
# ============================================================
print("\n=== SUMMARY STATS FOR PAPER ===")
for period in ['pre_pub', 'post_pub']:
    sub = df[df['period'] == period]
    label = "Pre-pub" if period == 'pre_pub' else "Post-pub"
    print(f"\n{label}:")
    print(f"  N = {len(sub)}")
    print(f"  Tickers = {sub['ticker'].nunique()}")
    print(f"  Years = {sub['year'].min()}-{sub['year'].max()}")
    print(f"  Avg 1d return = {sub['post_return_1d'].mean():.6f} (std={sub['post_return_1d'].std():.4f})")
    print(f"  Avg 5d return = {sub['post_return_5d'].mean():.6f} (std={sub['post_return_5d'].std():.4f})")
    print(f"  Avg IV level = {sub['iv_level'].mean():.4f}")
    print(f"  Avg IV speed = {sub['iv_speed'].mean():.6f}")
    print(f"  Avg IV asym  = {sub['iv_speed_asym'].mean():.6f}")

    # Key correlations
    for sig in ['iv_speed_asym', 'skew_change', 'pre_drift']:
        valid = sub[[sig, 'post_return_1d']].dropna()
        if len(valid) >= 10:
            corr, pval = stats.pearsonr(valid[sig], valid['post_return_1d'])
            print(f"  Corr({sig}, 1d) = {corr:.4f} (p={pval:.4f})")

print("\nAll figures generated!")
