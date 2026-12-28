"""Robustness of the trend AND HMM combination.

1. Lookback grid: SMA 100-300 and TSMOM 126-315 days, each combined with the
   HMM by AND, 1992-today and by sub-period.
2. Stationary block bootstrap (21-day mean block) of the excess-Sharpe
   difference: AND vs buy & hold, AND vs HMM only, AND vs trend only.
3. Equity and drawdown chart for the main variants.

Usage:
    python research/trend_x_hmm_robustness.py
"""

import numpy as np
import pandas as pd

from lib import OUT, base_frame, by_era, run, sig_hmm, sig_monthly_sma, sig_sma, sig_tsmom

ERAS = [
    ("1992-2006", "1992-01-01", "2006-12-31"),
    ("2007-today", "2007-01-01", None),
    ("1992-today", "1992-01-01", None),
]
N_BOOT = 2000
BLOCK = 21


def and_rule(t, h):
    both = pd.concat([t, h], axis=1)
    return both.min(axis=1).where(both.notna().all(axis=1))


def sharpe(x):
    return x.mean() / x.std() * np.sqrt(252)


def block_bootstrap_diff(a: pd.Series, b: pd.Series, rng) -> tuple[float, float, float]:
    """Stationary bootstrap of Sharpe(a) - Sharpe(b) on aligned daily excess returns."""
    x = pd.concat([a, b], axis=1).dropna().values
    n = len(x)
    obs = sharpe(pd.Series(x[:, 0])) - sharpe(pd.Series(x[:, 1]))
    diffs = np.empty(N_BOOT)
    p = 1.0 / BLOCK
    for k in range(N_BOOT):
        idx = np.empty(n, dtype=np.int64)
        i = rng.integers(n)
        for j in range(n):
            if j > 0 and rng.random() < p:
                i = rng.integers(n)
            idx[j] = i
            i = (i + 1) % n
        s = x[idx]
        diffs[k] = (s[:, 0].mean() / s[:, 0].std() - s[:, 1].mean() / s[:, 1].std()) * np.sqrt(252)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return obs, lo, hi, (diffs <= 0).mean()


def main():
    df = base_frame()
    hmm = sig_hmm(df)
    pd.set_option("display.width", 250, "display.max_columns", 40)

    # 1. lookback grid
    rows = {}
    for n in (100, 150, 200, 250, 300):
        t = sig_sma(df["spx"], n)
        for rule, e in (("Trend only", t.where(hmm.notna())), ("AND", and_rule(t, hmm))):
            r = by_era(df, e, ERAS)
            for era in r.index:
                rows[(f"SMA{n}", rule, era)] = r.loc[era]
    for n in (126, 189, 252, 315):
        t = sig_tsmom(df["spx"], df["cash"], n)
        for rule, e in (("Trend only", t.where(hmm.notna())), ("AND", and_rule(t, hmm))):
            r = by_era(df, e, ERAS)
            for era in r.index:
                rows[(f"TSMOM {n}d", rule, era)] = r.loc[era]
    grid = pd.DataFrame(rows).T
    grid.index.names = ["trend", "rule", "era"]
    grid.round(3).to_csv(OUT / "trend_x_hmm_grid.csv")
    print("=== lookback grid: excess Sharpe and max drawdown ===")
    g = grid[["Sharpe_xs", "MaxDD_%", "CAGR_%"]].unstack(["rule", "era"])
    print(g.round(2).to_string())
    hmm_only = by_era(df, hmm, ERAS)
    print("\nHMM only:")
    print(hmm_only[["Sharpe_xs", "MaxDD_%", "CAGR_%", "BH_Sharpe_xs", "BH_MaxDD_%", "BH_CAGR_%"]].round(2).to_string())

    # 2. bootstrap, 1992-today
    rng = np.random.default_rng(7)
    start = "1992-01-01"
    variants = {
        "AND SMA200": and_rule(sig_sma(df["spx"], 200), hmm),
        "AND 10-month SMA": and_rule(sig_monthly_sma(df["spx"], 10), hmm),
        "AND TSMOM 12m": and_rule(sig_tsmom(df["spx"], df["cash"], 252), hmm),
    }
    bts = {k: run(df, v).loc[start:] for k, v in variants.items()}
    base = run(df, hmm).loc[start:]
    xs = lambda bt: bt["strat"] - bt["cash"]
    ref = {
        "buy & hold": base["bench"] - base["cash"],
        "HMM only": xs(base),
        "SMA200 only": xs(run(df, sig_sma(df["spx"], 200).where(hmm.notna())).loc[start:]),
    }
    print(f"\n=== block bootstrap of excess-Sharpe difference, {start}-today ({N_BOOT} draws, mean block {BLOCK}d) ===")
    out = []
    for k, bt in bts.items():
        for rname, rser in ref.items():
            obs, lo, hi, p = block_bootstrap_diff(xs(bt), rser, rng)
            out.append({"strategy": k, "vs": rname, "dSharpe": obs, "CI95_lo": lo, "CI95_hi": hi, "P(diff<=0)": p})
    out = pd.DataFrame(out)
    print(out.round(3).to_string(index=False))
    out.round(4).to_csv(OUT / "trend_x_hmm_bootstrap.csv", index=False)

    # 3. chart
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    curves = {
        "Buy & hold (SPX price)": (1 + base["bench"]).cumprod(),
        "HMM only": (1 + base["strat"]).cumprod(),
        "SMA200 only": (1 + run(df, sig_sma(df["spx"], 200).where(hmm.notna())).loc[start:, "strat"]).cumprod(),
        "SMA200 AND HMM": (1 + bts["AND SMA200"]["strat"]).cumprod(),
        "TSMOM 12m AND HMM": (1 + bts["AND TSMOM 12m"]["strat"]).cumprod(),
    }
    colors = ["k", "#216e54", "#c28b2c", "#1f3b9c", "#a8322d"]
    fig, ax = plt.subplots(2, 1, figsize=(14, 9), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    for (name, eq), c in zip(curves.items(), colors):
        ax[0].semilogy(eq, label=name, color=c, lw=1.3 if "AND" in name else 0.9)
        ax[1].plot((eq / eq.cummax() - 1) * 100, color=c, lw=0.9)
    ax[0].legend(loc="upper left", frameon=False)
    ax[0].set_title("Trend AND HMM since 1992 (SPX price, T-bill cash, lag 2, 5 bps)")
    ax[1].set_title("Drawdown %")
    fig.tight_layout()
    fig.savefig(OUT / "trend_x_hmm_equity.png", dpi=110)


if __name__ == "__main__":
    main()
