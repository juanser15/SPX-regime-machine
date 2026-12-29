"""Round 3, part 2: out-of-sample check on other indices, rules unchanged.

For Nasdaq-100 (with VXN) and Russell 2000 (with RVX):
  - the VRP HMM is rebuilt from the index's own vol index and own realized vol,
    with exactly the same parameters (504-day window, 21-day spread, 4 seeds,
    Viterbi terminal state);
  - the trend layer is 12-month TSMOM on the index itself;
  - backtest on the index price, T-bill cash, lag 2, 5 bps.

Also tested: the SPX signals (SPX TSMOM, SPX HMM) used to time the other index,
and TSMOM alone on the long index history (Nasdaq-100 from 1986, Russell from
1988), which covers the 2000-02 Nasdaq crash.

Usage:
    python research/oos_indices.py
"""

import numpy as np
import pandas as pd

from hmm_90s_test import vrp_spread, walkforward
from lib import OUT, base_frame, load, metrics, run, sig_hmm, sig_tsmom

INDICES = {
    "Nasdaq-100": ("ndx", "vxn_fred"),
    "Russell 2000": ("rut", "rvx_fred"),
}
SHOW = ["CAGR_%", "BH_CAGR_%", "Sharpe_xs", "BH_Sharpe_xs", "MaxDD_%", "BH_MaxDD_%", "invested_%", "trades_yr"]


def frame(px: pd.Series) -> pd.DataFrame:
    df = pd.DataFrame({"px": px})
    df["ret"] = px.pct_change()
    df["cash"] = load("tbill3m").reindex(df.index).ffill() / 100 / 252
    return df


def on(off: pd.Series) -> pd.Series:
    return (1.0 - off).where(off.notna())


def AND(*sigs) -> pd.Series:
    b = pd.concat(sigs, axis=1)
    return b.min(axis=1).where(b.notna().all(axis=1))


def periods(start):
    return [("full HMM sample", start, None), ("to 2012", start, "2012-12-31"), ("2013-today", "2013-01-01", None)]


def main():
    pd.set_option("display.width", 250, "display.max_columns", 40)
    spx_df = base_frame()
    spx_hmm = sig_hmm(spx_df)
    spx_tsm = sig_tsmom(spx_df["spx"], spx_df["cash"], 252)
    rows = []
    for name, (px_name, iv_name) in INDICES.items():
        px = load(px_name)
        iv = load(iv_name)
        df = frame(px)
        vrp = vrp_spread(px.rename("spx"), iv)
        lab = walkforward(vrp, 1, OUT / f"hmm_labels_{px_name}_step1.csv")
        off = lab["risk_off"].reindex(df.index)
        hmm = on(off)
        hmm_c3 = on(off.rolling(3).min().where(off.notna()))
        tsm = sig_tsmom(px, df["cash"], 252)
        start = str(lab.index[0].date())
        variants = {
            "TSMOM 12m": tsm.where(hmm.notna()),
            "HMM (own vol index)": hmm,
            "TSMOM AND HMM": AND(tsm, hmm),
            "TSMOM AND HMM confirm 3d": AND(tsm, hmm_c3),
            "SPX TSMOM AND SPX HMM": AND(spx_tsm.reindex(df.index).ffill(), spx_hmm.reindex(df.index).ffill()).where(hmm.notna()),
        }
        for vname, e in variants.items():
            bt = run(df, e)
            for pname, s, en in periods(start):
                x = bt.loc[s:en]
                if len(x) > 250:
                    rows.append({"index": name, "variant": vname, "period": pname, "start": x.index[0].date(), **metrics(x)})
        # trend alone on the long history
        bt = run(df, tsm)
        for pname, s, en in [("TSMOM long history", None, None), ("2000-2002", "2000-01-01", "2002-12-31")]:
            x = bt.loc[s:en]
            rows.append({"index": name, "variant": "TSMOM 12m (long)", "period": pname, "start": x.index[0].date(), **metrics(x)})

    tbl = pd.DataFrame(rows).set_index(["index", "period", "variant"])
    tbl.round(3).to_csv(OUT / "oos_indices.csv")
    for (idx, per), g in tbl.groupby(level=[0, 1], sort=False):
        print(f"\n=== {idx} | {per} (from {g['start'].iloc[0]}) ===")
        print(g.droplevel([0, 1])[SHOW].round(2).to_string())


if __name__ == "__main__":
    main()
