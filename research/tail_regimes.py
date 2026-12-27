"""Measure how many and how large SPX tail events each period/year had, and test
whether the HMM's edge over buy & hold scales with tail intensity.

Tail measures (per calendar year and per period):
  n_tail_abs     days with SPX TR return <= -2.5% (fixed, ~worst 2% of days since 1992)
  n_tail_cond    days with return <= -3x trailing 63-day vol ("surprise" tails, vol-adjusted)
  tail_mass_%    sum of returns on the n_tail_abs days (how much the tails cost in total)
  worst_10d_%    worst rolling 10-day return (crash speed)
  max_dd_%       max drawdown within the window
  cluster_%      share of tail days that came within 10 sessions of another tail day

Strategy edge per year: HMM (SPX TR, cash at T-bill) minus SPX TR, in return and
in max drawdown. PPUT and VXTH edges are shown alongside for comparison.

Needs research/output/hmm_labels_vix_step1.csv and the data files used by
vs_option_hedges.py.

Usage:
    python research/tail_regimes.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hmm_90s_test import OUT, PERIODS  # noqa: E402
from vs_option_hedges import hmm_returns, series  # noqa: E402

TAIL_ABS = -0.025
TAIL_SIGMA = 3.0
VOL_WIN = 63
CLUSTER_GAP = 10


def tail_stats(r: pd.Series, vol: pd.Series) -> dict:
    r = r.dropna()
    tail = r <= TAIL_ABS
    cond = r <= -TAIL_SIGMA * vol.reindex(r.index)
    pos = np.flatnonzero(tail.values)
    clustered = sum(
        1 for i, p in enumerate(pos)
        if (i > 0 and p - pos[i - 1] <= CLUSTER_GAP) or (i < len(pos) - 1 and pos[i + 1] - p <= CLUSTER_GAP)
    )
    eq = (1 + r).cumprod()
    yrs = len(r) / 252
    return {
        "n_tail_abs": int(tail.sum()),
        "tail_per_yr": tail.sum() / yrs,
        "n_tail_cond": int(cond.sum()),
        "tail_mass_%": r[tail].sum() * 100,
        "worst_10d_%": ((1 + r).rolling(10).apply(np.prod, raw=True) - 1).min() * 100,
        "max_dd_%": (eq / eq.cummax() - 1).min() * 100,
        "cluster_%": clustered / len(pos) * 100 if len(pos) else np.nan,
    }


def perf(r: pd.Series) -> tuple[float, float]:
    r = r.dropna()
    eq = (1 + r).cumprod()
    return (eq.iloc[-1] - 1) * 100, (eq / eq.cummax() - 1).min() * 100


def edges(rets: pd.DataFrame, s, e) -> dict:
    x = rets.loc[s:e]
    b_ret, b_dd = perf(x["spxtr"])
    out = {"SPX_ret_%": b_ret}
    for c in ("hmm_tb", "pput", "vxth"):
        if x[c].notna().mean() < 0.9:
            out[f"{c}_excess_%"] = out[f"{c}_dd_saved_%"] = np.nan
            continue
        r, dd = perf(x[c])
        out[f"{c}_excess_%"] = r - b_ret
        out[f"{c}_dd_saved_%"] = dd - b_dd  # positive = shallower drawdown than SPX
    return out


def plot(yr: pd.DataFrame) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(16, 5))
    pairs = [("n_tail_abs", "hmm_tb_excess_%", "HMM excess return vs SPX (pp)"),
             ("n_tail_abs", "hmm_tb_dd_saved_%", "HMM drawdown saved vs SPX (pp)"),
             ("tail_mass_%", "hmm_tb_excess_%", "HMM excess return vs SPX (pp)")]
    for a, (xc, yc, yl) in zip(ax, pairs):
        a.scatter(yr[xc], yr[yc], s=22, color="#216e54")
        for y, row in yr.iterrows():
            a.annotate(str(y)[2:], (row[xc], row[yc]), fontsize=7, alpha=0.7,
                       xytext=(2, 2), textcoords="offset points")
        a.axhline(0, color="k", lw=0.5)
        rho = yr[[xc, yc]].corr(method="spearman").iloc[0, 1]
        a.set_title(f"{yl} vs {xc}\nSpearman rho = {rho:.2f}")
        a.set_xlabel(xc)
    fig.tight_layout()
    fig.savefig(OUT / "tail_regimes_scatter.png", dpi=110)


def main():
    spxtr = series("spxtr")
    lab = pd.read_csv(OUT / "hmm_labels_vix_step1.csv", index_col=0, parse_dates=True)["risk_off"]
    rets = pd.DataFrame({"spxtr": spxtr.pct_change()})
    rets["hmm_tb"] = hmm_returns(spxtr, lab, series("tbill3m"))
    for c in ("pput", "vxth"):
        rets[c] = series(f"cboe_{c}").pct_change().reindex(rets.index)
    vol = rets["spxtr"].rolling(VOL_WIN).std().shift(1)  # known before the day
    rets = rets.loc["1992-01-01":]

    pd.set_option("display.width", 250, "display.max_columns", 40)

    rows = []
    for name, s, e in PERIODS:
        rows.append({"period": name, **tail_stats(rets.loc[s:e, "spxtr"], vol), **edges(rets, s, e)})
    per = pd.DataFrame(rows).set_index("period")
    print("=== tail intensity and strategy edge by period ===")
    print(per.round(1).T)
    per.round(2).to_csv(OUT / "tail_regimes_periods.csv")

    yrs = []
    for y in range(1992, rets.index[-1].year + 1):
        s, e = f"{y}-01-01", f"{y}-12-31"
        yrs.append({"year": y, **tail_stats(rets.loc[s:e, "spxtr"], vol), **edges(rets, s, e)})
    yr = pd.DataFrame(yrs).set_index("year")
    yr.round(2).to_csv(OUT / "tail_regimes_years.csv")

    # bucket years by tail count
    yr["tail_bucket"] = pd.cut(yr["n_tail_abs"], [-1, 0, 4, 12, 1000],
                               labels=["0 tail days", "1-4", "5-12", "13+"])
    cols = ["SPX_ret_%", "hmm_tb_excess_%", "hmm_tb_dd_saved_%", "pput_excess_%", "pput_dd_saved_%",
            "vxth_excess_%", "vxth_dd_saved_%"]
    g = yr.groupby("tail_bucket", observed=True)
    buckets = g[cols].mean()
    buckets.insert(0, "years", g.size())
    buckets["hmm_beats_SPX_%"] = g["hmm_tb_excess_%"].apply(lambda s: (s > 0).mean() * 100)
    buckets["years_list"] = g.apply(lambda d: " ".join(str(i)[2:] for i in d.index))
    print("\n=== calendar years grouped by number of SPX days <= -2.5% (averages per year) ===")
    print(buckets.round(1).to_string())
    buckets.to_csv(OUT / "tail_regimes_buckets.csv")

    print("\n=== Spearman rank correlation across years (n = %d) ===" % len(yr))
    for xc in ("n_tail_abs", "n_tail_cond", "tail_mass_%", "worst_10d_%", "max_dd_%"):
        c = yr[[xc, "hmm_tb_excess_%", "hmm_tb_dd_saved_%"]].corr(method="spearman").iloc[0, 1:]
        print(f"  {xc:12s}  vs HMM excess return: {c.iloc[0]:+.2f}   vs HMM drawdown saved: {c.iloc[1]:+.2f}")

    print("\n=== per year ===")
    show = ["n_tail_abs", "n_tail_cond", "tail_mass_%", "worst_10d_%", "max_dd_%",
            "SPX_ret_%", "hmm_tb_excess_%", "hmm_tb_dd_saved_%", "pput_excess_%", "vxth_excess_%"]
    print(yr[show].round(1).to_string())
    plot(yr)


if __name__ == "__main__":
    main()
