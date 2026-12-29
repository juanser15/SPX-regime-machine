"""Round 3, part 1: a better fast layer.

Base strategy: TSMOM 12m AND fast layer (in SPX only when both are risk-on).
Fast-layer variants, all with fixed, round parameter values (no fitting):

  HMM                     the VRP HMM Viterbi label (baseline)
  HMM confirm 3d / 5d     HMM must say risk-off for 3 / 5 consecutive days
  HMM p>0.9               risk-off only when the filtered P(risk-off) > 0.9
  HMM separated           risk-off only when the fitted risk-off state's spread
                          sd is at least 2x the risk-on state's (clear regimes)
  VRP < 0                 plain sign of VIX(t-21) - RV21(t), no HMM
  Tail intensity          risk-off when >= 2 days <= -2.5% in the last 63 days
  VIX term structure      risk-off when VIX / VIX3M > 1 (backwardation), 2006+
  HMM or TS               risk-off when either HMM or term structure is
  HMM or tails            risk-off when either HMM or tail intensity is

Reported 1992-today and 2007-today (term structure exists from mid-2006), by
calendar-year tail bucket, to see whether the calm-year cost falls.

Usage:
    python research/round3_fast_layer.py
"""

import numpy as np
import pandas as pd

from lib import OUT, base_frame, by_era, load, run, sig_tsmom, sig_vrp_raw

ERAS = [
    ("1992-2006", "1992-01-01", "2006-12-31"),
    ("2007-today", "2007-01-01", None),
    ("1992-today", "1992-01-01", None),
]
SHOW = ["CAGR_%", "Sharpe_xs", "MaxDD_%", "Calmar", "invested_%", "trades_yr", "down_beta"]


def confirm_off(off: pd.Series, k: int) -> pd.Series:
    """Risk-off only after k consecutive risk-off days."""
    return off.rolling(k).min().where(off.notna())


def fast_layers(df: pd.DataFrame) -> dict[str, pd.Series]:
    lab = pd.read_csv(OUT / "hmm_labels_vix_step1.csv", index_col=0, parse_dates=True).reindex(df.index)
    off = lab["risk_off"]
    sep = (lab["sd_off"] / lab["sd_on"]) >= 2.0
    tails = (df["ret"] <= -0.025).astype(float).rolling(63).sum()
    vix3m = load("vix3m").reindex(df.index).ffill(limit=5)
    ts_off = (df["vix"] / vix3m > 1.0).astype(float).where(vix3m.notna())
    tail_off = (tails >= 2).astype(float).where(tails.notna())

    on = lambda o: (1.0 - o).where(o.notna())
    layers = {
        "HMM": on(off),
        "HMM confirm 3d": on(confirm_off(off, 3)),
        "HMM confirm 5d": on(confirm_off(off, 5)),
        "HMM p>0.9": on((lab["p_off"] > 0.9).astype(float).where(lab["p_off"].notna())),
        "HMM separated": on((off * sep).where(off.notna())),
        "VRP < 0": sig_vrp_raw(df),
        "Tail intensity": on(tail_off),
        "VIX term structure": on(ts_off),
        "HMM or TS": on(pd.concat([off, ts_off], axis=1).max(axis=1).where(off.notna() & ts_off.notna())),
        "HMM or tails": on(pd.concat([off, tail_off], axis=1).max(axis=1).where(off.notna())),
    }
    return layers


def tail_buckets(df, variants):
    rows = []
    bts = {k: run(df, v) for k, v in variants.items()}
    for y in range(1992, df.index[-1].year + 1):
        b = df.loc[str(y), "ret"].dropna()
        row = {"year": y, "tail_days": int((b <= -0.025).sum()), "SPX_%": ((1 + b).prod() - 1) * 100}
        for k, bt in bts.items():
            x = bt.loc[bt.index.year == y, "strat"]
            row[k] = ((1 + x).prod() - 1) * 100 - row["SPX_%"] if len(x) > 200 else np.nan
        rows.append(row)
    yr = pd.DataFrame(rows).set_index("year")
    yr["bucket"] = pd.cut(yr["tail_days"], [-1, 4, 12, 1000], labels=["0-4 (calm)", "5-12", "13+"])
    g = yr.groupby("bucket", observed=True)
    out = g[list(variants)].mean()
    out.insert(0, "years", g.size())
    return out, yr


def main():
    df = base_frame()
    tsm = sig_tsmom(df["spx"], df["cash"], 252)
    layers = fast_layers(df)
    pd.set_option("display.width", 250, "display.max_columns", 40)

    res, variants = {}, {}
    for name, f in layers.items():
        both = pd.concat([tsm, f], axis=1)
        e = both.min(axis=1).where(both.notna().all(axis=1))
        variants[f"TSMOM AND {name}"] = e
        res[("TSMOM AND", name)] = by_era(df, e, ERAS)
        res[("fast only", name)] = by_era(df, f, ERAS)
    tbl = pd.concat(res, names=["rule", "fast_layer", "era"])
    tbl.round(3).to_csv(OUT / "round3_fast_layer.csv")

    for era in ("1992-today", "2007-today"):
        print(f"\n=== {era} ===")
        x = tbl.xs(era, level="era")[SHOW]
        print(x.round(2).to_string())
    bh = by_era(df, pd.Series(1.0, index=df.index), ERAS)
    print("\nbuy & hold:", bh[["CAGR_%", "Sharpe_xs", "MaxDD_%"]].round(2).to_dict("index"))

    tb, yr = tail_buckets(df, variants)
    print("\n=== excess vs SPX (pp a year) by tail days in the year; NaN = layer not available that year ===")
    print(tb.round(1).T.to_string())
    tb.round(2).to_csv(OUT / "round3_fast_layer_tail_buckets.csv")
    yr.round(2).to_csv(OUT / "round3_fast_layer_years.csv")


if __name__ == "__main__":
    main()
