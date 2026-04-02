# Earnings IV Signal: Testing Informed Trading via Public Options Data

**Author:** Xuran (Jerry) Lyu, Duke University
**Date:** April 2026

## Overview

This project tests whether publicly observable implied volatility (IV) dynamics before earnings announcements predict post-earnings stock returns. The study is motivated by Ni, Pan, and Poteshman (2008, *Journal of Finance*), who found evidence of informed trading in options markets using **non-public** CBOE order flow data.

**Key Finding:** Using only publicly available OptionMetrics data from WRDS (1996–2025), we find that IV-based signals do **not** significantly predict post-earnings returns in either the pre-publication (1996–2007) or post-publication (2008–2025) period. This suggests that the informational advantage documented by NPS resides in proprietary order flow data rather than in publicly observable option prices — consistent with market efficiency for public information.

## Research Design

- **Data Source:** WRDS (OptionMetrics, IBES, Compustat)
- **Sample:** 2,868 earnings events across 32 stocks spanning 1996–2025
- **Signals:** IV speed, IV acceleration, IV level change, skew change, put-call ratio change, volume surge, IV speed asymmetry, pre-earnings drift
- **Methodology:** Pearson correlations, quintile portfolio sorts, rolling 5-year window analysis, pre- vs post-publication comparison

## Repository Structure

```
earnings-iv-signal/
├── code/
│   ├── phase2_wrds_iv_signal.py        # Main signal extraction (45 stocks, 2012-2025)
│   ├── phase2b_pre_vs_post.py          # Pre/post publication comparison (1996-2025)
│   └── generate_paper_figures.py       # Paper figure generation
├── paper/
│   ├── paper.tex                       # LaTeX source
│   └── paper.pdf                       # Compiled paper (17 pages)
├── figs/
│   ├── fig1_sample.png                 # Sample distribution
│   ├── fig3_quintiles.png              # Quintile analysis
│   ├── fig4_heatmap.png                # Signal correlation heatmap
│   ├── fig5_rolling.png                # Rolling window correlations
│   ├── fig6_iv_level.png               # IV level distributions
│   ├── phase2_iv_signals.png           # Phase 2 signal results
│   ├── phase2b_pre_vs_post.png         # Pre vs post comparison
│   └── phase2b_quintile_comparison.png # Quintile comparison
├── output/
│   ├── phase2_earnings_signals.csv     # Signal data (45 stocks, 2012-2025)
│   └── phase2b_pre_vs_post.csv         # Full dataset (32 stocks, 1996-2025)
├── LICENSE                             # MIT License
├── .gitignore
└── README.md
```

## Requirements

- Python 3.8+
- WRDS account with OptionMetrics, IBES, and Compustat access
- Required packages: `wrds`, `pandas`, `numpy`, `scipy`, `matplotlib`

## Usage

1. **Install dependencies:**
   ```bash
   pip install wrds pandas numpy scipy matplotlib
   ```

2. **Run signal extraction (requires WRDS credentials):**
   ```bash
   python code/phase2_wrds_iv_signal.py
   python code/phase2b_pre_vs_post.py
   ```

3. **Generate paper figures:**
   ```bash
   python code/generate_paper_figures.py
   ```

## Key Results

| Signal | Pre-pub ρ (1d) | Post-pub ρ (1d) | Interpretation |
|--------|---------------|-----------------|----------------|
| iv_speed_asym | -0.0133 | 0.0097 | Not significant |
| skew_change | -0.0032 | -0.0193 | Not significant |
| pre_drift | 0.0762** | 0.0176 | Decays post-publication |

The only signal showing statistical significance is `pre_drift` (pre-earnings price drift) in the pre-publication period, consistent with the post-earnings announcement drift (PEAD) literature (Ball & Brown 1968; Bernard & Thomas 1989) and the McLean & Pontiff (2016) finding that published anomalies attenuate.

## References

- Ni, S. X., Pan, J., & Poteshman, A. M. (2008). Volatility information trading in the option market. *Journal of Finance*, 63(3), 1059–1091.
- McLean, R. D., & Pontiff, J. (2016). Does academic research destroy stock return predictability? *Journal of Finance*, 71(1), 5–32.
- Ball, R., & Brown, P. (1968). An empirical evaluation of accounting income numbers. *Journal of Accounting Research*, 6(2), 159–178.

## License

MIT License — see [LICENSE](LICENSE) for details.
