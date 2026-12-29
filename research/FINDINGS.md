# VRP HMM regime model: does it work before 2007, and when does it work?

## 1. What we studied

**The model.** The Equity VRP Regime Monitor (Dapena, Serur & Siri, 2018; notebook
`vrp_hmm_viterbi_walkforward_robustness_v2`):

- Feature: forward-matched variance risk premium spread, `s_t = VIX(t-21) - RV21(t)`.
- Model: 2-state Gaussian HMM, refit every day on the trailing 504 sessions,
  z-scored inside the window, best log-likelihood of 4 seeds.
- Label: Viterbi terminal state; risk-off = the higher-variance state.
- Trading: out of SPX when risk-off, 2-day lag, 5 bps per unit of turnover.

The original notebook tests 2007 onward. A colleague said the model "did not
perform in the 90s". The user's view was that the 90s market was structurally
different (no VIX derivatives, a run-up frenzy that is hard for any active
strategy to beat), so judging the model on that period is misleading.

**The questions.**

1. Was the 1990s volatility market different from later decades?
2. Does the VIX methodology change (2003) explain anything?
3. How does the model perform, unchanged, from 1992?
4. How does it behave in tails: drawdowns, worst days, up/down beta?
5. How does it compare with buying option protection (Cboe PPUT, CLLZ, VXTH, BXM, PUT)?
6. Is its edge tied to the number and size of tail events?

**Data.** SPX (^GSPC, from 1950) and VIX (^VIX, from 1990) from Yahoo; VXO
(old VIX methodology, 1986-2021) and 3-month T-bill from FRED; SPX total return
(^SP500TR) from Yahoo; Cboe strategy indices from cdn.cboe.com. All cached in
`data/`.

**Conventions.** Price-index backtests use SPX without dividends and cash at 0%.
The option-hedge and tail-regime comparisons use SPX total return, and the HMM
earns the T-bill rate when out of the market. The Cboe indices are rule-based,
priced at mid with no trading costs; the HMM pays 5 bps per trade.

## 2. Findings

### 2.1 The 1990s were a different volatility regime (`era_vol_study.py`)

| | 1990-94 | 1995-99 | 2003-07 | 2009-19 | 2022-today |
|---|---|---|---|---|---|
| SPX return, % a year | 5.2 | 23.2 | 11.9 | 12.0 | 8.7 |
| Realized vol % | 12.0 | 15.9 | 12.3 | 14.9 | 17.4 |
| VIX median | 15.7 | 20.0 | 14.3 | 15.8 | 17.8 |
| Vol clustering (autocorrelation of absolute returns) | 0.09 | 0.16 | 0.04 | 0.20 | 0.16 |
| Correlation of SPX returns with VIX changes | -0.59 | -0.77 | -0.74 | -0.83 | -0.79 |
| VRP mean (VIX minus next-month realized vol) | 5.4 | 5.5 | 3.9 | 3.9 | 3.4 |
| % of days with negative VRP | 6 | 9 | 8 | 16 | 17 |

- Early 90s: very quiet. Little vol clustering, weaker spot-vol link, steady and
  rarely negative VRP.
- Late 90s: high VIX (median 20) during a +23% a year bull market. That breaks
  the "high vol means a bad state" mapping.
- **The VIX methodology is not the issue.** The pre-2003 VIX history is
  recalculated on today's method. The old-method VXO correlates 0.987 with it
  (mean gap +0.27 points), and running the HMM on VXO makes 1992-2006 worse.

### 2.2 The model run unchanged from 1992 (`hmm_90s_test.py`)

| Period | Strategy Sharpe | B&H Sharpe | Strategy CAGR | B&H CAGR | Strategy max DD | B&H max DD | % invested |
|---|---|---|---|---|---|---|---|
| 1992-94 | 0.38 | 0.46 | 2.2% | 3.9% | -8.0% | -8.9% | 48% |
| 1995-99 | 1.40 | 1.54 | 17.4% | 26.1% | -12.1% | -19.3% | 71% |
| 2000-02 | -1.26 | -0.62 | -19.6% | -15.8% | -52.2% | -49.2% | 47% |
| 2003-06 | 0.85 | 1.02 | 9.3% | 12.7% | -14.1% | -14.1% | 70% |
| 1992-2006 | 0.38 | 0.60 | 3.9% | 8.7% | -53.1% | -49.2% | 61% |
| 2007-today | 0.86 | 0.52 | 11.2% | 8.7% | -34.5% | -56.8% | 71% |

(SPX price index, cash 0%. The 2007-today row matches the original notebook.)

- The colleague is right that the model underperforms buy & hold before 2007.
- 1992-94: the two fitted states are nearly identical, so the HMM splits noise.
- 1995-99: much lower return, but max drawdown fell from -19% to -12%. This
  matches the user's view: a defensive strategy gives up return in a frenzied
  rally while still doing its defensive job.
- 2000-02 is the real failure. A slow grind lower with implied vol above
  realized, so the VRP rarely went negative and the model stayed invested
  through most of the fall.
- The model refits on a rolling 2-year window, so it was never calibrated on
  post-2007 data. It adapted to the 90s and still had no edge there.

### 2.3 Up/down beta (`updown_beta.py`)

Monthly returns, strategy vs SPX:

| Period | Up beta | Down beta |
|---|---|---|
| 1995-99 | 0.79 | 0.02 |
| 2000-02 | 0.64 | 0.91 |
| 2007-12 | 1.03 | 0.22 |
| 2013-18 | 0.92 | 0.42 |
| 2019-today | 0.63 | 0.12 |

- The late 90s had some of the best asymmetry in the sample. 2000-02 is
  inverted: invested in the falls, out for the rebounds.
- Over rolling 36-month windows, down beta is below up beta 81% of the time.
  The last year looks like 2000-02 (down beta above 1), which is worth watching.
- On daily returns, up and down betas are equal. A signal acted on two days
  later avoids bad weeks and months, not individual days.

### 2.4 Tail events and drawdown episodes (`tail_events.py`)

- The strategy reduced the fall in 10 of the 12 SPX drawdowns deeper than 10%
  since 1992. For example: 1998 -7.9% vs -19.3%, GFC -33.9% vs -56.8%,
  Q4 2018 -5.2% vs -19.8%, Covid 0% vs -33.9%, 2025 -9.4% vs -18.9%.
- The two misses were summer 1999 (fully invested) and 2000-02 (-49.6% vs -49.1%).
- 90s tail protection: worst month -5.8% vs -14.6%, worst day -3.0% vs -6.9%.
- The cost: it misses roughly 50-64% of SPX's best days, and its rebounds after
  a trough are usually smaller than SPX's. The GFC is the one exception.
- The Covid result is causal, not look-ahead: the VRP turned negative on
  10 Feb 2020 after the late-January wobble, 9 days before the market peak.

### 2.5 Compared with option tail hedges (`vs_option_hedges.py`)

April 2006 to today, total return:

| | CAGR | Sharpe | Max DD | Up / down beta (monthly) |
|---|---|---|---|---|
| SPX TR | 10.9% | 0.63 | -55.3% | 1.00 / 1.00 |
| HMM (cash at T-bill) | 13.4% | 1.02 | -32.7% | 0.80 / 0.21 |
| PPUT (SPX + 5% OTM put) | 8.1% | 0.64 | -42.0% | 0.79 / 0.36 |
| CLLZ (zero-cost collar) | 7.4% | 0.55 | -47.2% | 0.68 / 0.82 |
| VXTH (SPX + VIX calls) | 9.5% | 0.64 | -43.3% | 0.90 / -0.22 |
| BXM (buy-write) | 6.1% | 0.49 | -40.1% | 0.48 / 0.90 |
| PUT (put-write) | 8.7% | 0.61 | -37.1% | 0.41 / 0.88 |

- Since 2006 the HMM beats every Cboe hedge on return, Sharpe and drawdown.
- 1995-99: the HMM had a smaller max drawdown than PPUT (-11.8% vs -17.3%) at a
  similar Sharpe.
- 2000-02: puts win (PPUT -35% vs HMM -50%), because a monthly put pays on
  every month that falls more than 5%, however slowly.
- PPUT costs about 3 points of return a year in normal markets. VXTH is the only
  truly convex hedge (+27.6% in the Covid crash) but loses in slow declines.
- The HMM and puts fail in different markets, so they could complement each
  other.

### 2.6 The edge scales with tail intensity (`tail_regimes.py`)

Calendar years grouped by the number of SPX TR days at or below -2.5%:

| Tail days in the year | Years | SPX return | HMM excess | HMM beat SPX | PPUT excess | VXTH excess |
|---|---|---|---|---|---|---|
| 0 | 12 | +16.5% | -5.1 pp | 8% | -4.0 pp | -7.3 pp |
| 1-4 | 10 | +21.4% | -4.6 pp | 10% | -7.3 pp | -10.9 pp |
| 5-12 | 9 | +2.4% | +1.8 pp | 67% | -1.8 pp | +0.1 pp |
| 13+ (2008, 2009, 2020, 2022) | 4 | -2.6% | +16.4 pp | 100% | +2.0 pp | +23.7 pp |

- Rank correlation across 35 years between tail count and HMM excess return is
  +0.63, and with drawdown saved +0.62.
- **The effect is not just down years.** Controlling for SPX's annual return,
  the partial correlation is still +0.58. In up years only it is +0.55
  (2009 +13 pp, 2011 +10 pp, 2020 +20 pp).
- Tail days averaged 3 a year in 1992-2006 and 6.7 a year since 2007. Most of
  the pre-2007 sample was low-tail, which explains most of the gap.
- 70-78% of tail days come within 10 sessions of another one. The model
  profits from these clusters: it goes risk-off after the first tails and sits
  out the rest.
- The plain tail count predicts the edge better than vol-adjusted 3-sigma days
  (+0.63 vs +0.28). What pays is a run of large down days, not single surprises.

### 2.7 Multi-horizon, round 1: trend signals and trend x HMM (`trend_signals.py`, `trend_x_hmm.py`, `trend_x_hmm_robustness.py`)

Basis: SPX price, T-bill when out of the market, lag 2, 5 bps.

- **Trend signals since 1955 predict risk, not return.** In a downtrend the next
  21 days have higher vol (17% vs 12%), about 3x the tail days and more than
  twice the chance of a >5% monthly loss. Forward 12-month returns are similar.
- **They fix the HMM's blind spot.** Max drawdown in 2000-02 falls to -11% to
  -22% (B&H -49%), and in the 1970s to -13% to -17% (B&H -48%). SMA200 since
  1955: excess Sharpe 0.40 vs 0.28, max drawdown -22% vs -57%. Fast lookbacks
  (SMA100, 6-month TSMOM) are worse. The yield curve is useless for timing.
- **2x2 states since 1992 (SMA200 x HMM):** downtrends carry high vol and tail
  risk whatever the HMM says. In uptrends an HMM risk-off barely raises risk
  but cuts forward return (6.4% vs 11.8% a year): these are vol shocks inside
  bull markets.
- **The combination that works is AND (both must be risk-on), not OR.**
  1992-today, TSMOM 12m AND HMM: CAGR 8.5% (B&H 8.7%) while invested 53% of
  the time, excess Sharpe 0.63 (B&H 0.41, HMM 0.55), max drawdown -13% (B&H
  -57%, HMM -52%), +2.1% a year in 2000-02. OR ("HMM only acts in downtrends")
  keeps the -50% to -58% drawdowns.
- **Robust:** SMA 150-300 and TSMOM 9-15 months AND HMM all give max drawdown
  -12% to -20% and Sharpe 0.53-0.63.
- **Not proven:** block bootstrap gives Sharpe gains vs B&H of +0.16 to +0.23
  (p 0.05-0.16) and vs HMM only of +0.02 to +0.09 (not significant). The robust
  gain is drawdown, not risk-adjusted return. HMM only still ends with more
  wealth since 2007.

### 2.8 Multi-horizon, round 2: slow HMM, graded exposure, vol targeting (`slow_hmm.py`, `multiscale.py`)

- **Slow HMM** (weekly 4-week return and 13-week log vol, 2 or 3 states,
  expanding window, filtered probability): it does not beat simple trend rules.
  Since 1960 its excess Sharpe is 0.15-0.23 vs SMA200 0.38. It is very slow,
  invested only 42-57% of the time, and misses recoveries (1960s, 2009-12). It
  was fully out for all of 2000-02, but that alone does not make up for it.
- **Graded exposure** by 2x2 cell (half in when only one layer is risk-off,
  etc.) does not beat the plain AND on a risk-adjusted basis. "Average"
  exposure raises CAGR but brings back -27% to -35% drawdowns.
- **Vol targeting** (12%, EWMA) on top of AND cuts drawdown slightly but lowers
  Sharpe and return. On its own it barely improves on B&H (Sharpe 0.44 vs 0.41).
- **Tail buckets:** trend AND HMM earns more than the HMM in years with 5-12
  tail days (+6.3 pp vs +2.4 pp, this is where 2000-02 sits), less in extreme
  years (+10.8 vs +16.7) and still loses 5-7 pp in calm years.
- **Conclusion of round 2:** the simplest combination wins. 12-month TSMOM or a
  10-month SMA, AND the fast VRP HMM. Extra complexity (slow HMM, grading, vol
  targeting) adds nothing robust.

### 2.9 Multi-horizon, round 3: better fast layer and out-of-sample indices (`round3_fast_layer.py`, `oos_indices.py`)

Base: TSMOM 12m AND a fast layer, SPX price, T-bill cash, lag 2, 5 bps.

- **The VRP HMM is still the best fast layer.** Alternatives, 1992-today
  (excess Sharpe / max drawdown): HMM 0.63 / -13%; HMM confirmed 3 days 0.66 /
  -14% (slightly better, fewer trades); confirmed 5 days 0.60 / -17%;
  P(off) > 0.9 0.56 / -20%; raw VRP < 0 sign 0.46 / -21%; tail intensity
  0.39 / -20%. The HMM adds real value over the raw VRP sign.
- **VIX term structure (VIX/VIX3M > 1, 2007+) is a poor timing signal**:
  0.30 / -24% when combined, and adding it to the HMM makes things worse. It
  flips too late and too often (15 trades a year).
- **The calm-year cost is structural.** In years with 0-4 tail days every
  variant lags SPX by 4.6-7.9 pp a year; the least costly ones also lose most of
  the gain in bad years. It is the premium paid for the protection.
- **Out of sample, same rules unchanged:**
  - Nasdaq-100 (HMM on VXN, from 2003): HMM alone excess Sharpe 0.94 vs B&H
    0.67, max drawdown -23% vs -54%; TSMOM AND HMM 0.79 / -21% (to 2012: -14%
    vs -54%). TSMOM alone on Nasdaq since 1986: drawdown -40% vs -83%, 2000-02
    -6.8% a year vs -35.9%.
  - Russell 2000 (HMM on RVX, from 2006): its own HMM barely helps (0.33 vs
    0.31, drawdown -46%), and own TSMOM AND own HMM fails since 2013. But SPX
    TSMOM AND SPX HMM timing the Russell works: 0.51 vs 0.31, drawdown -28% vs
    -60%. The regime is a market-wide (SPX/VIX) signal; small-cap vol indices
    are a worse input.

## 3. Conclusions

1. **The colleague is right on the numbers.** Run unchanged, the model trails
   buy & hold over 1992-2006.
2. **The user is right on the reason for the 90s,** but the reason is not the
   VIX construction. The 90s were a low-tail market: few large down days, a
   steady VRP and a strong rally. A defensive strategy loses return there.
   Even so, the HMM cut drawdowns and kept a down beta near zero in 1995-99.
3. **The real weakness is slow bear markets (2000-02),** where the VRP signal
   does not trigger even though tail days are frequent.
4. **The model is a tail-cluster detector.** Its edge rises with the number and
   size of clustered tail events. Since 2007 such markets have been common,
   and the model beats both buy & hold and every Cboe option-hedge index.
5. **The price of protection** is missing about half of the best rally days and
   lagging in calm, low-tail years (about -5 pp a year).
6. **Two horizons are better than one,** as independent vetoes. A long-term
   trend filter (12-month TSMOM or 10-month SMA) catches slow bears; the VRP HMM
   catches vol shocks inside bull markets. Requiring both to be risk-on keeps
   B&H-like returns with max drawdown around -13% to -18% since 1992. The gain
   is in drawdown; the Sharpe gain is not statistically significant yet.

## 4. Next steps

1. Cut the cost in calm years (-5 to -7 pp): stay invested when the HMM's two
   states are not clearly separated, or require confirmation before going out.
2. More fast signals: VIX term structure (VIX/VIX3M, from 2007), breadth,
   high-yield spreads, and a real-time tail-intensity measure.
3. Out-of-sample checks: apply the same rules unchanged to other indices
   (Nasdaq, Russell 2000, Europe), walk-forward the choice of rule, and
   leave-one-crisis-out.
4. A small PPUT/VXTH allocation alongside, for the extreme crash years.

## 5. Files

| Script | What it does |
|---|---|
| `research/era_vol_study.py` | SPX vol, VIX, VXO and VRP statistics by era |
| `research/hmm_90s_test.py` | The HMM unchanged since 1992, with VIX or VXO |
| `research/updown_beta.py` | Up/down beta by period and rolling |
| `research/tail_events.py` | Tail metrics, tail days, drawdown episodes |
| `research/vs_option_hedges.py` | HMM vs Cboe PPUT, CLLZ, VXTH, BXM, PUT |
| `research/tail_regimes.py` | Tail count and size by period/year vs HMM edge |
| `research/lib.py` | Shared data, causal signals, backtest and metrics |
| `research/trend_signals.py` | Trend signals since 1955 by era, robustness |
| `research/trend_x_hmm.py` | 2x2 trend x HMM states and AND/OR/average rules |
| `research/trend_x_hmm_robustness.py` | Lookback grid and block bootstrap for AND |
| `research/slow_hmm.py` | Slow weekly regime HMM (2 or 3 states) |
| `research/multiscale.py` | Slow HMM, graded exposure, vol targeting, tail buckets |
| `research/round3_fast_layer.py` | Fast-layer variants (confirmation, VRP sign, tails, VIX term structure) |
| `research/oos_indices.py` | Same rules on Nasdaq-100 and Russell 2000 |

Outputs (tables and charts) are in `research/output/`. Data is in `data/`.
`research/README.md` has the run commands. Run order: `era_vol_study.py`, then
`hmm_90s_test.py` (needed by the others), then any of the rest; the
multi-horizon scripts run from `research/` (`slow_hmm.py` before `multiscale.py`). Requirements:
Python 3.11+, `pandas numpy matplotlib hmmlearn yfinance`.
