"""Tail events by period: how the VRP HMM strategy did on SPX's worst (and best)
days, weeks and months, plus every SPX drawdown deeper than 10% since 1992.

Tail thresholds are fixed on the full 1992-today sample, so every period is
measured against the same yardstick.

Needs research/output/hmm_labels_<variant>_step1.csv from hmm_90s_test.py.

Usage:
    python research/tail_events.py [--variant vix|vxo]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hmm_90s_test import OUT, PERIODS, backtest, load_csv  # noqa: E402

DD_MIN = -0.10  # drawdown episodes deeper than this


def cvar(r: pd.Series, q: float) -> float:
    return r[r <= r.quantile(q)].mean()


def tail_metrics(bt: pd.DataFrame, w: pd.DataFrame, m: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, s, e in PERIODS:
        d = bt.loc[s:e]
        if len(d) < 100:
            continue
        row = {"period": name}
        for col, lab in (("strat", "S"), ("bench", "BH")):
            row[f"worst_day_{lab}_%"] = d[col].min() * 100
            row[f"worst_month_{lab}_%"] = m.loc[s:e, col].min() * 100
            row[f"CVaR1%_day_{lab}_%"] = cvar(d[col], 0.01) * 100
            row[f"CVaR5%_week_{lab}_%"] = cvar(w.loc[s:e, col], 0.05) * 100
            row[f"skew_day_{lab}"] = d[col].skew()
        rows.append(row)
    return pd.DataFrame(rows).set_index("period")


def event_table(freq_df: pd.DataFrame, lo: float, hi: float) -> pd.DataFrame:
    """Per period: SPX tail events (below lo / above hi), how many the strategy was
    invested for, and average strategy vs SPX return on them."""
    rows = []
    for name, s, e in PERIODS:
        x = freq_df.loc[s:e]
        if len(x) < 10:
            continue
        dn, up = x[x["bench"] <= lo], x[x["bench"] >= hi]
        rows.append({
            "period": name,
            "n_crash": len(dn),
            "crash_avg_SPX_%": dn["bench"].mean() * 100,
            "crash_avg_strat_%": dn["strat"].mean() * 100,
            "crash_avoided_%": (dn["exposure"] < 0.5).mean() * 100 if len(dn) else np.nan,
            "n_rally": len(up),
            "rally_avg_SPX_%": up["bench"].mean() * 100,
            "rally_avg_strat_%": up["strat"].mean() * 100,
            "rally_missed_%": (up["exposure"] < 0.5).mean() * 100 if len(up) else np.nan,
        })
    return pd.DataFrame(rows).set_index("period")


def drawdown_episodes(bt: pd.DataFrame) -> pd.DataFrame:
    eq = (1 + bt["bench"]).cumprod()
    eq_s = (1 + bt["strat"]).cumprod()
    dd = eq / eq.cummax() - 1
    rows, in_dd, start = [], False, None
    for t, v in dd.items():
        if not in_dd and v < 0:
            in_dd, start = True, eq.loc[:t].idxmax()
        elif in_dd and v == 0:
            seg = dd.loc[start:t]
            if seg.min() <= DD_MIN:
                rows.append((start, seg.idxmin(), t))
            in_dd = False
    if in_dd:
        seg = dd.loc[start:]
        if seg.min() <= DD_MIN:
            rows.append((start, seg.idxmin(), None))
    out = []
    for pk, tr, rec in rows:
        fall = slice(pk, tr)
        rebound = slice(tr, rec) if rec is not None else slice(tr, None)
        out.append({
            "peak": pk.date(), "trough": tr.date(),
            "recovered": rec.date() if rec is not None else "not yet",
            "SPX_fall_%": (eq.loc[tr] / eq.loc[pk] - 1) * 100,
            "strat_fall_%": (eq_s.loc[tr] / eq_s.loc[pk] - 1) * 100,
            "invested_in_fall_%": bt.loc[fall, "exposure"].mean() * 100,
            "SPX_rebound_%": (eq.loc[rebound].iloc[-1] / eq.loc[tr] - 1) * 100,
            "strat_rebound_%": (eq_s.loc[rebound].iloc[-1] / eq_s.loc[tr] - 1) * 100,
            "invested_in_rebound_%": bt.loc[rebound, "exposure"].mean() * 100,
        })
    return pd.DataFrame(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=["vix", "vxo"], default="vix")
    a = p.parse_args()
    tag = f"{a.variant}_step1"

    spx = load_csv("spx")
    lab = pd.read_csv(OUT / f"hmm_labels_{tag}.csv", index_col=0, parse_dates=True)
    bt = backtest(spx, lab["risk_off"]).loc["1992-01-01":]

    def agg(rule):
        r = (1 + bt[["strat", "bench"]]).resample(rule).prod() - 1
        r["exposure"] = bt["exposure"].resample(rule).mean()
        return r

    w, m = agg("W-FRI"), agg("ME")
    pd.set_option("display.width", 250, "display.max_columns", 40)

    tm = tail_metrics(bt, w, m)
    print(f"=== tail metrics, strategy (S) vs SPX buy & hold (BH) — {tag} ===")
    print(tm.round(2).T)

    q = {}
    for lab_, df in (("daily", bt), ("weekly", w), ("monthly", m)):
        lo, hi = df["bench"].quantile(0.02), df["bench"].quantile(0.98)
        q[lab_] = (lo, hi)
        t = event_table(df, lo, hi)
        print(f"\n=== {lab_} SPX tail events: worst 2% (<= {lo*100:.1f}%) and best 2% (>= {hi*100:.1f}%) ===")
        print(t.round(1))
        t.round(2).to_csv(OUT / f"tail_events_{lab_}_{tag}.csv")

    ep = drawdown_episodes(bt)
    print(f"\n=== SPX drawdowns deeper than {abs(DD_MIN)*100:.0f}% since 1992 ===")
    print(ep.round(1).to_string(index=False))
    tm.round(3).to_csv(OUT / f"tail_metrics_{tag}.csv")
    ep.round(2).to_csv(OUT / f"drawdown_episodes_{tag}.csv", index=False)


if __name__ == "__main__":
    main()
