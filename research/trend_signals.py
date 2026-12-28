"""Layer 1: long/mid-term trend signals on SPX since 1955.

For each signal:
  1. What happened after risk-on vs risk-off days (forward 21-day and 252-day
     return, volatility, tail days): does the state carry information?
  2. A timing backtest (in SPX when risk-on, T-bill when risk-off, lag 2, 5 bps)
     by era, including the slow bears of the 1970s and 2000-02.
  3. Parameter robustness for the SMA and TSMOM families (neighbouring lookbacks).

Usage:
    python research/trend_signals.py
"""

import pandas as pd

from lib import ERAS, OUT, base_frame, by_era, forward_stats, sig_sma, sig_tsmom, trend_signals

SHOW = ["CAGR_%", "BH_CAGR_%", "Sharpe_xs", "BH_Sharpe_xs", "MaxDD_%", "BH_MaxDD_%",
        "invested_%", "trades_yr", "up_beta", "down_beta"]


def main():
    df = base_frame()
    sigs = trend_signals(df)
    pd.set_option("display.width", 250, "display.max_columns", 40)

    # 1. information content
    info = []
    for name, s in sigs.items():
        f21 = forward_stats(df, s, 21)
        f252 = forward_stats(df, s, 252)[["fwd252_ret_ann_%"]]
        f = f21.join(f252)
        f["signal"] = name
        info.append(f.reset_index().rename(columns={"sig": "state"}))
    info = pd.concat(info).set_index(["signal", "state"])
    print("=== what happened after each state (full history of each signal) ===")
    print(info.round(2).to_string())
    info.round(3).to_csv(OUT / "trend_forward_stats.csv")

    # 2. timing backtests by era
    all_eras = {}
    for name, s in sigs.items():
        all_eras[name] = by_era(df, s)
    tbl = pd.concat(all_eras, names=["signal", "era"])
    tbl.round(3).to_csv(OUT / "trend_backtest_eras.csv")

    print("\n=== excess Sharpe by era (strategy; B&H in last row) ===")
    sh = tbl["Sharpe_xs"].unstack(0)
    sh["B&H"] = tbl["BH_Sharpe_xs"].unstack(0).iloc[:, 0]
    print(sh.reindex([e[0] for e in ERAS]).round(2).to_string())

    print("\n=== max drawdown % by era ===")
    dd = tbl["MaxDD_%"].unstack(0)
    dd["B&H"] = tbl["BH_MaxDD_%"].unstack(0).iloc[:, 0]
    print(dd.reindex([e[0] for e in ERAS]).round(1).to_string())

    print("\n=== CAGR % by era ===")
    cg = tbl["CAGR_%"].unstack(0)
    cg["B&H"] = tbl["BH_CAGR_%"].unstack(0).iloc[:, 0]
    print(cg.reindex([e[0] for e in ERAS]).round(1).to_string())

    print("\n=== full-sample detail ===")
    full = {k: v.loc[v.index.intersection(["1955-today", "1992-2006", "2007-today"])] for k, v in all_eras.items()}
    print(pd.concat(full)[SHOW].round(2).to_string())

    # 3. robustness: neighbouring lookbacks
    rob = {}
    for n in (100, 150, 200, 250, 300):
        rob[f"SMA{n}"] = by_era(df, sig_sma(df["spx"], n)).loc["1955-today"]
    for n in (126, 189, 252, 315):
        rob[f"TSMOM {n}d"] = by_era(df, sig_tsmom(df["spx"], df["cash"], n)).loc["1955-today"]
    rob = pd.DataFrame(rob).T[SHOW]
    print("\n=== robustness to lookback, 1955-today ===")
    print(rob.round(2).to_string())
    rob.round(3).to_csv(OUT / "trend_robustness.csv")


if __name__ == "__main__":
    main()
