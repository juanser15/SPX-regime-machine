"""Round 2 of the multi-horizon study.

A. Slow regime HMM (weekly, price only) vs simple trend rules since 1960.
B. Multi-scale: slow HMM or trend (background) combined with the fast VRP HMM.
C. Graded exposure by 2x2 cell instead of 0/1, and volatility targeting.
D. Tail-regime check: edge by number of tail days per year for the main variants.

Exposure by cell, written (trend up & HMM on, trend up & HMM off,
trend down & HMM on, trend down & HMM off):
  AND      (1, 0,   0,    0)
  G-half   (1, 0.5, 0,    0)
  G-avg    (1, 0.5, 0.5,  0)
  G-tilt   (1, 0.5, 0.25, 0)
Vol targeting: exposure x min(1, 12% / EWMA vol), EWMA lambda 0.94, known at t.

Needs hmm_labels_vix_step1.csv (hmm_90s_test.py) and slow_hmm_{2,3}state.csv (slow_hmm.py).

Usage:
    python research/multiscale.py
"""

import numpy as np
import pandas as pd

from lib import ANN, ERAS, OUT, base_frame, by_era, run, metrics, sig_hmm, sig_monthly_sma, sig_sma, sig_tsmom

ERAS_92 = [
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
CELLS = {
    "AND": (1, 0, 0, 0),
    "G-half": (1, 0.5, 0, 0),
    "G-avg": (1, 0.5, 0.5, 0),
    "G-tilt": (1, 0.5, 0.25, 0),
}
VOL_TARGET = 0.12
SHOW = ["CAGR_%", "vol_%", "Sharpe_xs", "MaxDD_%", "Calmar", "invested_%", "trades_yr", "up_beta", "down_beta"]


def slow_signal(df: pd.DataFrame, k: int) -> pd.Series:
    s = pd.read_csv(OUT / f"slow_hmm_{k}state.csv", index_col=0, parse_dates=True)
    return (1.0 - s["risk_off"]).reindex(df.index).ffill()


def ewma_vol(ret: pd.Series, lam: float = 0.94) -> pd.Series:
    return np.sqrt((ret ** 2).ewm(alpha=1 - lam, adjust=False).mean() * ANN)


def graded(trend: pd.Series, hmm: pd.Series, w) -> pd.Series:
    t, h = trend, hmm
    e = (t * h * w[0] + t * (1 - h) * w[1] + (1 - t) * h * w[2] + (1 - t) * (1 - h) * w[3])
    return e.where(t.notna() & h.notna())


def vol_scale(df: pd.DataFrame, expo: pd.Series) -> pd.Series:
    scale = (VOL_TARGET / ewma_vol(df["ret"])).clip(upper=1.0)
    return expo * scale


def tail_years(df: pd.DataFrame, variants: dict[str, pd.Series]) -> pd.DataFrame:
    bts = {k: run(df, v).loc["1992-01-01":] for k, v in variants.items()}
    ref = next(iter(bts.values()))
    rows = []
    for y in range(1992, df.index[-1].year + 1):
        b = ref.loc[str(y), "bench"]
        row = {"year": y, "tail_days": int((b <= -0.025).sum()), "SPX_%": ((1 + b).prod() - 1) * 100}
        for k, bt in bts.items():
            row[k] = ((1 + bt.loc[str(y), "strat"]).prod() - 1) * 100 - row["SPX_%"]
        rows.append(row)
    yr = pd.DataFrame(rows).set_index("year")
    yr["bucket"] = pd.cut(yr["tail_days"], [-1, 0, 4, 12, 1000], labels=["0", "1-4", "5-12", "13+"])
    g = yr.groupby("bucket", observed=True)
    out = g[list(variants)].mean()
    out.insert(0, "years", g.size())
    out.insert(1, "SPX_%", g["SPX_%"].mean())
    return out


def main():
    df = base_frame()
    px = df["spx"]
    hmm = sig_hmm(df)
    slow2, slow3 = slow_signal(df, 2), slow_signal(df, 3)
    sma200 = sig_sma(px, 200)
    tsmom = sig_tsmom(px, df["cash"], 252)
    m10 = sig_monthly_sma(px, 10)
    pd.set_option("display.width", 250, "display.max_columns", 40)

    # A. slow HMM vs trend rules since 1960
    eras60 = [e for e in ERAS if e[1] >= "1955" and e[0] != "1955-1969 postwar"]
    eras60 = [("1960-1969", "1960-01-01", "1969-12-31"), ("1960-today", "1960-01-01", None)] + eras60
    a = {
        "Slow HMM 2-state": by_era(df, slow2, eras60),
        "Slow HMM 3-state": by_era(df, slow3, eras60),
        "SMA200": by_era(df, sma200.where(slow2.notna()), eras60),
        "TSMOM 12m": by_era(df, tsmom.where(slow2.notna()), eras60),
    }
    ta = pd.concat(a, names=["signal", "era"])
    ta.round(3).to_csv(OUT / "multiscale_A_slow_vs_trend.csv")
    order = [e[0] for e in eras60 if e[0] != "1955-today"]
    for metric in ("Sharpe_xs", "MaxDD_%", "CAGR_%"):
        t = ta[metric].unstack(0)
        t["B&H"] = ta["BH_" + metric].unstack(0).iloc[:, 0] if "BH_" + metric in ta else np.nan
        print(f"\n=== A. {metric}: slow HMM vs trend rules ===")
        print(t.reindex([o for o in order if o in t.index]).round(2).to_string())
    print("\nA. time in risk-on since 1960:",
          {k: round(float(v.loc['1960':].mean()) * 100, 1) for k, v in
           {"slow2": slow2, "slow3": slow3, "sma200": sma200, "tsmom": tsmom}.items()})

    # B + C. multi-scale combinations with the fast VRP HMM, graded and vol-targeted
    backgrounds = {"SMA200": sma200, "TSMOM 12m": tsmom, "10-month SMA": m10, "Slow HMM 2-state": slow2,
                   "Slow HMM 3-state": slow3}
    res = {("B&H vol-target 12%", "-"): by_era(df, vol_scale(df, pd.Series(1.0, index=df.index).where(hmm.notna())), ERAS_92),
           ("HMM only", "-"): by_era(df, hmm, ERAS_92)}
    for bname, bg in backgrounds.items():
        res[("Background only", bname)] = by_era(df, bg.where(hmm.notna()), ERAS_92)
        for cname, w in CELLS.items():
            e = graded(bg, hmm, w)
            res[(cname, bname)] = by_era(df, e, ERAS_92)
            if cname in ("AND", "G-half"):
                res[(cname + " + VT", bname)] = by_era(df, vol_scale(df, e), ERAS_92)
    tb = pd.concat(res, names=["rule", "background", "era"])
    tb.round(3).to_csv(OUT / "multiscale_BC_combinations.csv")

    bh = tb.xs(("HMM only", "-"))
    print("\n=== buy & hold ===")
    print(bh[["BH_CAGR_%", "BH_Sharpe_xs", "BH_MaxDD_%"]].round(2).to_string())
    full = tb.xs("1992-today", level="era")[SHOW]
    print("\n=== B/C. 1992-today ===")
    print(full.round(2).to_string())
    for metric in ("Sharpe_xs", "MaxDD_%"):
        print(f"\n=== B/C. {metric} by era ===")
        print(tb[metric].unstack("era")[[e[0] for e in ERAS_92]].round(2).to_string())

    # D. tail-regime check
    variants = {
        "HMM only": hmm,
        "SMA200": sma200.where(hmm.notna()),
        "TSMOM AND HMM": graded(tsmom, hmm, CELLS["AND"]),
        "TSMOM G-half": graded(tsmom, hmm, CELLS["G-half"]),
        "Slow2 AND HMM": graded(slow2, hmm, CELLS["AND"]),
        "Slow2 G-half": graded(slow2, hmm, CELLS["G-half"]),
        "TSMOM G-half + VT": vol_scale(df, graded(tsmom, hmm, CELLS["G-half"])),
    }
    ty = tail_years(df, variants)
    print("\n=== D. excess return vs SPX (pp a year) by number of tail days in the year ===")
    print(ty.round(1).to_string())
    ty.round(2).to_csv(OUT / "multiscale_D_tail_buckets.csv")

    # chart: equity of the main candidates
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 1, figsize=(14, 9), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    plot_set = {"Buy & hold": None, "HMM only": hmm, "TSMOM AND HMM": variants["TSMOM AND HMM"],
                "TSMOM G-half": variants["TSMOM G-half"], "Slow2 G-half": variants["Slow2 G-half"],
                "TSMOM G-half + VT": variants["TSMOM G-half + VT"]}
    colors = ["k", "#216e54", "#a8322d", "#1f3b9c", "#c28b2c", "#7a3fa0"]
    for (name, e), c in zip(plot_set.items(), colors):
        bt = run(df, e if e is not None else hmm).loc["1992-01-01":]
        r = bt["bench"] if e is None else bt["strat"]
        eq = (1 + r).cumprod()
        ax[0].semilogy(eq, label=name, color=c, lw=1.2)
        ax[1].plot((eq / eq.cummax() - 1) * 100, color=c, lw=0.9)
    ax[0].legend(loc="upper left", frameon=False)
    ax[0].set_title("Multi-scale regime strategies since 1992 (SPX price, T-bill cash, lag 2, 5 bps)")
    ax[1].set_title("Drawdown %")
    fig.tight_layout()
    fig.savefig(OUT / "multiscale_equity.png", dpi=110)


if __name__ == "__main__":
    main()
