"""Compare the VRP HMM risk-on/off strategy with Cboe option-based tail hedges.

All series are total return, so the HMM is rebuilt on SPX total return
(^SP500TR) with the same labels, lag 2 and 5 bps. Two HMM versions: cash earns
0% in risk-off (as in the notebook) and cash earns the 3-month T-bill (as the
Cboe indices' collateral does where they hold any).

Cboe indices (daily history from cdn.cboe.com):
  PPUT  SPX + long monthly 5% OTM put                    (protection, pays premium)
  CLLZ  SPX + long 5% OTM put / short call, zero cost    (collar)
  VXTH  SPX + long 30-delta 1M VIX calls (0-1% weight)   (VIX tail hedge, from 2006)
  BXM   SPX + short monthly ATM call                     (buy-write, sells upside)
  PUT   short monthly ATM SPX put, T-bill collateral     (put-write, sells insurance)

Needs research/output/hmm_labels_vix_step1.csv from hmm_90s_test.py.

Usage:
    python research/vs_option_hedges.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hmm_90s_test import COST_BPS, DATA, LAG_BARS, OUT, PERIODS  # noqa: E402

CBOE = ["pput", "cllz", "vxth", "bxm", "put"]
NAMES = {
    "spxtr": "SPX TR (B&H)", "hmm": "HMM (cash 0%)", "hmm_tb": "HMM (cash T-bill)",
    "pput": "PPUT 5% put", "cllz": "CLLZ collar", "vxth": "VXTH VIX calls",
    "bxm": "BXM buy-write", "put": "PUT put-write",
}
DD_MIN = -0.10


def series(name: str) -> pd.Series:
    s = pd.read_csv(DATA / f"{name}.csv", index_col=0, parse_dates=True).iloc[:, 0]
    s = pd.to_numeric(s, errors="coerce").dropna()
    return s[~s.index.duplicated()].sort_index().rename(name)


def hmm_returns(px: pd.Series, risk_off: pd.Series, tbill: pd.Series | None) -> pd.Series:
    df = pd.concat([px.rename("px"), risk_off.rename("sig")], axis=1, sort=True).dropna()
    r = df["px"].pct_change()
    e = 1.0 - df["sig"].shift(LAG_BARS)
    dE = e.diff().abs()
    out = e * r - COST_BPS / 1e4 * dE
    if tbill is not None:
        rf = (tbill.reindex(df.index).ffill() / 100.0) / 252.0
        out = out + (1.0 - e) * rf
    return out.iloc[LAG_BARS + 1:]


def metrics(r: pd.Series, mkt: pd.Series) -> dict:
    r = r.dropna()
    eq = (1 + r).cumprod()
    yrs = len(r) / 252
    mm = (1 + pd.concat([r, mkt], axis=1, sort=True).dropna()).resample("ME").prod() - 1
    up, dn = mm.iloc[:, 1] > 0, mm.iloc[:, 1] < 0
    slope = lambda m: np.polyfit(mm.iloc[:, 1][m], mm.iloc[:, 0][m], 1)[0] if m.sum() > 3 else np.nan
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    mdd = (eq / eq.cummax() - 1).min()
    return {
        "CAGR_%": cagr * 100,
        "vol_%": r.std() * np.sqrt(252) * 100,
        "Sharpe": r.mean() / r.std() * np.sqrt(252),
        "MaxDD_%": mdd * 100,
        "Calmar": cagr / abs(mdd) if mdd < 0 else np.nan,
        "worst_month_%": mm.iloc[:, 0].min() * 100,
        "up_beta_m": slope(up),
        "down_beta_m": slope(dn),
    }


def episodes(rets: pd.DataFrame) -> pd.DataFrame:
    eq = (1 + rets).cumprod()
    b = eq["spxtr"]
    dd = b / b.cummax() - 1
    found, in_dd, start = [], False, None
    for t, v in dd.items():
        if not in_dd and v < 0:
            in_dd, start = True, b.loc[:t].idxmax()
        elif in_dd and v == 0:
            if dd.loc[start:t].min() <= DD_MIN:
                found.append((start, dd.loc[start:t].idxmin(), t))
            in_dd = False
    if in_dd and dd.loc[start:].min() <= DD_MIN:
        found.append((start, dd.loc[start:].idxmin(), eq.index[-1]))
    rows = []
    for pk, tr, rec in found:
        row = {"episode": f"{pk:%Y-%m} -> {tr:%Y-%m}"}
        for c in rets.columns:
            s = eq[c]
            if pd.isna(s.loc[pk]):
                row[f"{c}_fall"] = row[f"{c}_rebound"] = np.nan
                continue
            row[f"{c}_fall"] = (s.loc[tr] / s.loc[pk] - 1) * 100
            row[f"{c}_rebound"] = (s.loc[rec] / s.loc[tr] - 1) * 100
        rows.append(row)
    return pd.DataFrame(rows).set_index("episode")


def plot(rets: pd.DataFrame, start: str, fname: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = rets.loc[start:].dropna(axis=1, how="all")
    first_year = x.loc[: pd.Timestamp(start) + pd.DateOffset(years=1)]
    x = x.loc[:, first_year.notna().any()]  # only series live at start
    eq = (1 + x.fillna(0)).cumprod()
    fig, ax = plt.subplots(2, 1, figsize=(14, 9), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    style = {"spxtr": ("k", 1.0), "hmm": ("#216e54", 1.6), "hmm_tb": ("#3fa37a", 1.2)}
    for c in eq:
        col, lw = style.get(c, (None, 0.9))
        ax[0].semilogy(eq[c], label=NAMES[c], color=col, lw=lw)
        ax[1].plot((eq[c] / eq[c].cummax() - 1) * 100, color=col, lw=lw * 0.8)
    ax[0].legend(loc="upper left", frameon=False, ncol=2)
    ax[0].set_title(f"HMM risk-on/off vs Cboe option hedges, total return, growth of 1 since {start}")
    ax[1].set_title("Drawdown %")
    fig.tight_layout()
    fig.savefig(OUT / fname, dpi=110)


def main():
    spxtr = series("spxtr")
    tb = series("tbill3m")
    lab = pd.read_csv(OUT / "hmm_labels_vix_step1.csv", index_col=0, parse_dates=True)["risk_off"]

    rets = pd.DataFrame({"spxtr": spxtr.pct_change()})
    rets["hmm"] = hmm_returns(spxtr, lab, None)
    rets["hmm_tb"] = hmm_returns(spxtr, lab, tb)
    for c in CBOE:
        s = series(f"cboe_{c}")
        rets[c] = s.pct_change().reindex(rets.index)
    rets = rets.loc["1992-01-01":]

    pd.set_option("display.width", 250, "display.max_columns", 40)
    allp = PERIODS + [("2006-04-today (VXTH live)", "2006-04-03", None)]
    tables = {}
    for name, s, e in allp:
        x = rets.loc[s:e]
        rows = {}
        for c in rets.columns:
            r = x[c].dropna()
            if len(r) < 0.9 * len(x):  # series not live for the whole period
                continue
            rows[NAMES[c]] = metrics(r, x["spxtr"])
        tables[name] = pd.DataFrame(rows).T
        print(f"\n=== {name} ===")
        print(tables[name].round(2))
    pd.concat(tables, names=["period", "strategy"]).round(3).to_csv(OUT / "vs_option_hedges_periods.csv")

    ep = episodes(rets)
    fall = ep[[c for c in ep if c.endswith("_fall")]].rename(columns=lambda c: NAMES[c[:-5]])
    reb = ep[[c for c in ep if c.endswith("_rebound")]].rename(columns=lambda c: NAMES[c[:-8]])
    print(f"\n=== fall from SPX TR peak to trough, % (drawdowns deeper than {abs(DD_MIN)*100:.0f}%) ===")
    print(fall.round(1))
    print("\n=== rebound from trough to SPX TR recovery, % ===")
    print(reb.round(1))
    ep.round(2).to_csv(OUT / "vs_option_hedges_episodes.csv")

    plot(rets, "1992", "vs_option_hedges_1992.png")
    plot(rets, "2006-04", "vs_option_hedges_2006.png")


if __name__ == "__main__":
    main()
