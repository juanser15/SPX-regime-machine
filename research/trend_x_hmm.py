"""Layer 2: is the short-term VRP HMM conditional on the long-term trend?

Since 1992 (when VIX, and so the HMM, exists):
  1. 2x2 states (trend on/off x HMM on/off): forward 21-day return, vol, tail
     days and probability of a >5% loss, for several trend definitions.
  2. Combined strategies for each trend signal T:
       HMM only        in when HMM risk-on
       Trend only      in when T risk-on
       AND             in only when both are risk-on (either can take you out)
       OR              out only when both are risk-off (HMM acts only in downtrends)
       Average         exposure = (T + HMM) / 2, so 0, 0.5 or 1
     by era, with the same lag, costs and T-bill cash as lib.run().

Needs research/output/hmm_labels_vix_step1.csv from hmm_90s_test.py.

Usage:
    python research/trend_x_hmm.py
"""

import pandas as pd

from lib import OUT, base_frame, by_era, sig_hmm, trend_signals

ERAS = [
    ("1992-1999", "1992-01-01", "1999-12-31"),
    ("2000-2002", "2000-01-01", "2002-12-31"),
    ("2003-2006", "2003-01-01", "2006-12-31"),
    ("2007-2012", "2007-01-01", "2012-12-31"),
    ("2013-2018", "2013-01-01", "2018-12-31"),
    ("2019-today", "2019-01-01", None),
    ("1992-2006", "1992-01-01", "2006-12-31"),
    ("2007-today", "2007-01-01", None),
    ("1992-today", "1992-01-01", None),
]
TRENDS = ["SMA200", "10-month SMA", "SMA50>SMA200", "TSMOM 12m", "Drawdown > -10%", "Credit spread < 1y mean"]
SHOW = ["CAGR_%", "Sharpe_xs", "MaxDD_%", "Calmar", "invested_%", "trades_yr", "up_beta", "down_beta"]


def cell_stats(df: pd.DataFrame, trend: pd.Series, hmm: pd.Series, horizon: int = 21) -> pd.DataFrame:
    r = df["ret"].shift(-2)  # earliest tradable return after the signal (lag 2)
    fwd = pd.DataFrame(index=df.index)
    fwd["ret"] = (1 + r).rolling(horizon).apply(lambda x: x.prod(), raw=True).shift(-(horizon - 1)) - 1
    fwd["vol"] = r.rolling(horizon).std().shift(-(horizon - 1)) * 252 ** 0.5
    fwd["tails"] = (r <= -0.025).astype(float).rolling(horizon).sum().shift(-(horizon - 1))
    fwd["trend"] = trend.map({1.0: "trend up", 0.0: "trend down"})
    fwd["hmm"] = hmm.map({1.0: "HMM on", 0.0: "HMM off"})
    fwd = fwd.loc["1992-01-01":].dropna()
    g = fwd.groupby(["trend", "hmm"])
    return pd.DataFrame({
        "share_%": g.size() / len(fwd) * 100,
        "fwd21_ret_ann_%": g["ret"].mean() * 252 / horizon * 100,
        "fwd21_vol_%": g["vol"].mean() * 100,
        "tail_days_per_21d": g["tails"].mean(),
        "P(fwd21 < -5%)_%": g["ret"].apply(lambda x: (x < -0.05).mean() * 100),
    })


def main():
    df = base_frame()
    trends = {k: v for k, v in trend_signals(df).items() if k in TRENDS}
    hmm = sig_hmm(df)
    pd.set_option("display.width", 250, "display.max_columns", 40)

    cells = pd.concat({k: cell_stats(df, t, hmm) for k, t in trends.items()}, names=["trend_signal"])
    print("=== 2x2 states since 1992: what happened over the next 21 sessions ===")
    print(cells.round(2).to_string())
    cells.round(3).to_csv(OUT / "trend_x_hmm_cells.csv")

    results = {}
    results[("HMM only", "-")] = by_era(df, hmm, ERAS)
    for name, t in trends.items():
        both = pd.concat([t, hmm], axis=1)
        ready = both.notna().all(axis=1)
        results[("Trend only", name)] = by_era(df, t.where(ready), ERAS)
        results[("AND", name)] = by_era(df, both.min(axis=1).where(ready), ERAS)
        results[("OR", name)] = by_era(df, both.max(axis=1).where(ready), ERAS)
        results[("Average", name)] = by_era(df, both.mean(axis=1).where(ready), ERAS)
    tbl = pd.concat(results, names=["rule", "trend", "era"])
    tbl.round(3).to_csv(OUT / "trend_x_hmm_strategies.csv")

    bh = tbl.xs(("HMM only", "-"))[["BH_CAGR_%", "BH_Sharpe_xs", "BH_MaxDD_%"]]
    print("\n=== buy & hold (SPX price, T-bill cash basis) ===")
    print(bh.round(2).to_string())

    for metric, fmt in (("Sharpe_xs", 2), ("MaxDD_%", 1), ("CAGR_%", 1)):
        print(f"\n=== {metric} by era ===")
        m = tbl[metric].unstack("era")[[e[0] for e in ERAS]]
        print(m.round(fmt).to_string())

    print("\n=== 1992-today detail ===")
    print(tbl.xs("1992-today", level="era")[SHOW].round(2).to_string())


if __name__ == "__main__":
    main()
