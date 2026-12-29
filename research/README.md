# Research

## era_vol_study.py

Compares SPX realized vol, VIX, VXO (old VIX methodology) and the variance risk
premium across market eras since 1990, to check whether the 1990s look like
later periods.

```
pip install yfinance pandas matplotlib
python research/era_vol_study.py            # download fresh data (Yahoo + FRED)
python research/era_vol_study.py --offline  # rerun on the CSVs in data/
```

Outputs go to `research/output/`: `era_stats.csv`, `vix_bucket_mix.csv`,
`eras_overview.png`, `vix_by_era.png`.

## hmm_90s_test.py

Runs the VRP HMM regime model (2-state Gaussian HMM on VIX(t-21) - RV21(t),
504-day rolling window, Viterbi terminal state, lag 2, 5 bps) unchanged on the
full history since 1990, and reports performance by period. `--variant vxo`
swaps VIX for VXO (the pre-2003 VIX methodology) to test whether the VIX
back-calculation matters.

```
python research/hmm_90s_test.py --variant vix   # exact daily refit, ~2 min on 4 cores
python research/hmm_90s_test.py --variant vxo
```

Outputs: `hmm_periods_<variant>_step1.csv`, `hmm_labels_<variant>_step1.csv`,
`hmm_since_1992_<variant>_step1.png`.

## updown_beta.py

Up-market and down-market beta and capture ratios of the HMM strategy vs SPX,
by period and rolling (252-day on daily returns, 36-month on monthly returns).
Run after `hmm_90s_test.py`.

```
python research/updown_beta.py --variant vix
```

## tail_events.py

Tail risk by period: worst day/month, daily CVaR 1%, weekly CVaR 5%, skew; how
the strategy did on SPX's worst and best 2% of days, weeks and months
(thresholds fixed on the full sample); and every SPX drawdown deeper than 10%
since 1992 (fall and rebound, strategy vs SPX). Run after `hmm_90s_test.py`.

## vs_option_hedges.py

HMM risk-on/off (on SPX total return, cash at 0% or at the 3-month T-bill) vs
Cboe option-strategy indices: PPUT (5% put protection), CLLZ (zero-cost
collar), VXTH (VIX tail hedge), BXM (buy-write), PUT (put-write). Per-period
metrics, monthly up/down beta, and fall/rebound in every SPX drawdown > 10%.
Data: `data/cboe_*.csv` from cdn.cboe.com, `data/spxtr.csv` (^SP500TR),
`data/tbill3m.csv` (FRED DTB3).

## tail_regimes.py

Counts and sizes SPX tail events per period and per calendar year (days
<= -2.5%, vol-adjusted 3-sigma days, total tail loss, worst 10-day return, max
drawdown, clustering) and relates them to the HMM's excess return and
drawdown saved vs SPX TR (PPUT and VXTH alongside). Groups years by tail count
and reports Spearman correlations. Run after `hmm_90s_test.py`.

## Trend x HMM study (multi-horizon)

- `lib.py`: shared data loading, causal signals (SMA, 10-month SMA, SMA cross,
  TSMOM, drawdown, credit spread, yield curve, HMM, raw VRP), backtest (lag 2,
  5 bps, T-bill cash, SPX price basis) and metrics.
- `trend_signals.py`: long/mid-term trend signals since 1955: forward returns
  by state, backtests by era, lookback robustness.
- `trend_x_hmm.py`: 2x2 states (trend x HMM) since 1992 and combination rules
  (AND, OR, average).
- `trend_x_hmm_robustness.py`: lookback grid for trend AND HMM, block
  bootstrap of Sharpe differences, equity chart.

Run from `research/` after `hmm_90s_test.py`. Extra data: `data/baa10y.csv`,
`data/t10y3m.csv` (FRED).
- `slow_hmm.py`: slow weekly regime HMM (price only, 2 or 3 states, expanding
  window, filtered probability), labels to `slow_hmm_<k>state.csv`.
- `multiscale.py`: slow HMM vs trend since 1960; background x fast HMM with
  AND and graded exposure; vol targeting; tail buckets.
- `round3_fast_layer.py`: fast-layer variants under TSMOM AND (confirmation
  days, probability threshold, raw VRP, tail intensity, VIX/VIX3M).
- `oos_indices.py`: same rules on Nasdaq-100 (VXN) and Russell 2000 (RVX).
  Extra data: `data/vix3m.csv`, `ndx.csv`, `rut.csv` (Yahoo), `vxn_fred.csv`,
  `rvx_fred.csv` (FRED).
