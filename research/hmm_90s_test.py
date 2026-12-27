"""Run the VRP HMM regime model (Dapena, Serur & Siri, 2018; notebook v2) on the
full VIX history since 1990, to see how it behaves in the 1990s.

The model is unchanged from vrp_hmm_viterbi_walkforward_robustness_v2:
  feature  s_t = VIX_{t-21} - RV_t(21)        (forward-matched VRP spread)
  model    2-state Gaussian HMM, rolling 504-session window, z-scored in-window,
           best log-likelihood over 4 seeds, risk-off = higher-variance state
  label    Viterbi terminal state path[-1] (causal)
  backtest exposure_j = 0 if risk_off_{j-2} else 1, 5 bps per unit turnover

Only the sample changes. SPY starts in 1993, so the backtest uses the SPX price
index (no dividends) for strategy and buy & hold alike.

Variants:
  vix        exact model, daily refit
  vxo        same, but implied vol from VXO (the pre-2003 VIX methodology, FRED)
             instead of VIX, to test whether the VIX back-calculation matters

Usage:
    python research/hmm_90s_test.py [--variant vix|vxo] [--step N]
"""

import argparse
import logging
import math
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "research" / "output"

WIN, H_VOL, SEEDS, MIN_COVAR, N_ITER, TOL = 504, 21, 4, 0.05, 300, 1e-4
LAG_BARS, COST_BPS = 2, 5.0


def load_csv(name: str) -> pd.Series:
    return pd.read_csv(DATA / f"{name}.csv", index_col=0, parse_dates=True).iloc[:, 0].rename(name)


def vrp_spread(spx: pd.Series, iv: pd.Series, h: int = H_VOL) -> pd.Series:
    df = pd.concat([spx, iv], axis=1, sort=True).dropna()
    r = np.log(df.iloc[:, 0]).diff() * 100.0
    rv = r.rolling(h).std() * np.sqrt(252.0)
    return (df.iloc[:, 1].shift(h) - rv).dropna().rename("vrp")


def fit_label(x: np.ndarray):
    """Replica of fit_label_exact() from the notebook."""
    warnings.filterwarnings("ignore")
    logging.getLogger("hmmlearn").setLevel(logging.ERROR)
    from hmmlearn.hmm import GaussianHMM

    mu, sd = float(x.mean()), float(x.std())
    if not math.isfinite(sd) or sd <= 0:
        return 0, np.nan, np.nan, np.nan, np.nan, np.nan
    X = ((x - mu) / sd).reshape(-1, 1)
    best = None
    for k in range(SEEDS):
        try:
            m = GaussianHMM(n_components=2, covariance_type="full", n_iter=N_ITER, tol=TOL,
                            random_state=k, min_covar=MIN_COVAR).fit(X)
            ll = m.score(X)
            if best is None or ll > best[0]:
                best = (ll, m)
        except Exception:
            pass
    if best is None:
        return 0, np.nan, np.nan, np.nan, np.nan, np.nan
    m = best[1]
    path = m.predict(X)
    covs = m.covars_.reshape(2, -1)[:, 0]
    off = int(np.argmax(covs))
    on = 1 - off
    p_off = float(m.predict_proba(X)[-1][off])
    mean_on = float(m.means_[on, 0] * sd + mu)
    mean_off = float(m.means_[off, 0] * sd + mu)
    sd_on = float(np.sqrt(covs[on]) * sd)
    sd_off = float(np.sqrt(covs[off]) * sd)
    return int(path[-1] == off), p_off, mean_on, mean_off, sd_on, sd_off


def _worker(task):
    d, win = task
    return (d, *fit_label(np.asarray(win)))


def walkforward(s: pd.Series, step: int, cache: Path) -> pd.DataFrame:
    if cache.exists():
        return pd.read_csv(cache, index_col=0, parse_dates=True)
    vals, idx = s.values, s.index
    tasks = [(idx[t], vals[t - WIN + 1: t + 1]) for t in range(WIN - 1, len(vals))
             if (t - (WIN - 1)) % step == 0 or t == len(vals) - 1]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as ex:
        res = list(ex.map(_worker, tasks, chunksize=32))
    cols = ["risk_off", "p_off", "mean_on", "mean_off", "sd_on", "sd_off"]
    out = pd.DataFrame([r[1:] for r in res], index=[r[0] for r in res], columns=cols)
    out = out.reindex(idx[idx >= out.index[0]]).ffill()  # causal forward fill between refits
    out["risk_off"] = out["risk_off"].astype(int)
    out.to_csv(cache)
    print(f"{len(tasks):,} windows fitted in {time.time() - t0:.0f}s")
    return out


def backtest(px: pd.Series, sig: pd.Series) -> pd.DataFrame:
    """Vectorized replica of the notebook's run_backtest()."""
    df = pd.concat([px.rename("px"), sig.rename("sig")], axis=1, sort=True).dropna()
    r = df["px"].pct_change()
    e = (1.0 - df["sig"].shift(LAG_BARS)).iloc[LAG_BARS:]
    r = r.iloc[LAG_BARS:]
    dE = e.diff().abs()
    dE.iloc[0] = e.iloc[0]
    c = COST_BPS / 1e4
    strat = e * r - c * dE
    bench = r.copy()
    bench.iloc[0] -= c
    return pd.DataFrame({"exposure": e, "strat": strat, "bench": bench, "trade": dE})


def metrics(r: pd.Series) -> dict:
    eq = (1 + r).cumprod()
    yrs = len(r) / 252
    return {
        "CAGR_%": (eq.iloc[-1] ** (1 / yrs) - 1) * 100,
        "vol_%": r.std() * np.sqrt(252) * 100,
        "Sharpe": r.mean() / r.std() * np.sqrt(252),
        "MaxDD_%": (eq / eq.cummax() - 1).min() * 100,
    }


PERIODS = [
    ("1992-1994", "1992-01-01", "1994-12-31"),
    ("1995-1999", "1995-01-01", "1999-12-31"),
    ("2000-2002", "2000-01-01", "2002-12-31"),
    ("2003-2006", "2003-01-01", "2006-12-31"),
    ("2007-2012", "2007-01-01", "2012-12-31"),
    ("2013-2018", "2013-01-01", "2018-11-30"),
    ("2019-today", "2018-12-01", None),
    ("1992-2006 (pre-notebook)", "1992-01-01", "2006-12-31"),
    ("2007-today (notebook sample)", "2007-01-01", None),
]


def report(bt: pd.DataFrame, lab: pd.DataFrame, vrp: pd.Series) -> pd.DataFrame:
    rows = []
    for name, s, e in PERIODS:
        x = bt.loc[s:e]
        if len(x) < 100:
            continue
        ms, mb = metrics(x["strat"]), metrics(x["bench"])
        l = lab.loc[s:e]
        v = vrp.loc[s:e]
        rows.append({
            "period": name,
            "strat_CAGR_%": ms["CAGR_%"], "bh_CAGR_%": mb["CAGR_%"],
            "strat_Sharpe": ms["Sharpe"], "bh_Sharpe": mb["Sharpe"],
            "strat_MaxDD_%": ms["MaxDD_%"], "bh_MaxDD_%": mb["MaxDD_%"],
            "time_invested_%": x["exposure"].mean() * 100,
            "trades_per_yr": x["trade"].sum() / (len(x) / 252),
            # what B&H earned on days the model was out vs in (annualized)
            "bh_ret_when_out_%": x.loc[x["exposure"] == 0, "bench"].mean() * 252 * 100,
            "bh_ret_when_in_%": x.loc[x["exposure"] == 1, "bench"].mean() * 252 * 100,
            "vrp_mean": v.mean(), "vrp_sd": v.std(), "vrp_%neg": (v < 0).mean() * 100,
            "state_on_mean": l["mean_on"].mean(), "state_off_mean": l["mean_off"].mean(),
            "state_on_sd": l["sd_on"].mean(), "state_off_sd": l["sd_off"].mean(),
        })
    return pd.DataFrame(rows).set_index("period")


def plot(bt: pd.DataFrame, lab: pd.DataFrame, vrp: pd.Series, tag: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(3, 1, figsize=(14, 10), sharex=True,
                           gridspec_kw={"height_ratios": [2, 1, 1]})
    eq_s = (1 + bt["strat"]).cumprod()
    eq_b = (1 + bt["bench"]).cumprod()
    ax[0].semilogy(eq_b, color="#1f3b5c", lw=1, label="SPX buy & hold (price)")
    ax[0].semilogy(eq_s, color="#216e54", lw=1.2, label="HMM risk-on/off")
    off = bt["exposure"] == 0
    ax[0].fill_between(bt.index, eq_b.min(), eq_b.max() * 1.5, where=off, color="#a8322d",
                       alpha=0.12, step="post", label="out of market")
    ax[0].axvline(pd.Timestamp("2007-01-01"), color="#c28b2c", ls=":", lw=1.5)
    ax[0].legend(loc="upper left", frameon=False)
    ax[0].set_title(f"VRP HMM since 1992 ({tag}); dotted line = notebook start (2007)")
    v = vrp.loc[bt.index[0]:]
    ax[1].plot(v, lw=0.5, color="#1f3b5c")
    ax[1].axhline(0, color="#a8322d", lw=0.8, ls="--")
    ax[1].set_ylim(-30, 25)
    ax[1].set_title("VRP spread VIX(t-21) - RV21(t), vol pts (clipped at -30)")
    ax[2].plot(lab["sd_on"], lw=0.8, label="risk-on state sd")
    ax[2].plot(lab["sd_off"], lw=0.8, label="risk-off state sd")
    ax[2].set_ylim(0, 25)
    ax[2].legend(loc="upper left", frameon=False)
    ax[2].set_title("Fitted state volatilities of the spread (vol pts)")
    fig.tight_layout()
    fig.savefig(OUT / f"hmm_since_1992_{tag}.png", dpi=110)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=["vix", "vxo"], default="vix")
    p.add_argument("--step", type=int, default=1, help="refit every N sessions (1 = exact daily)")
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    spx = load_csv("spx")
    iv = load_csv(a.variant)
    vrp = vrp_spread(spx, iv)
    tag = f"{a.variant}_step{a.step}"
    lab = walkforward(vrp, a.step, OUT / f"hmm_labels_{tag}.csv")
    bt = backtest(spx, lab["risk_off"])
    bt = bt.loc["1992-01-01":]
    table = report(bt, lab, vrp)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(f"\n=== {tag} ===")
    print(table.round(2).T)
    table.round(3).to_csv(OUT / f"hmm_periods_{tag}.csv")
    plot(bt, lab, vrp, tag)


if __name__ == "__main__":
    main()
