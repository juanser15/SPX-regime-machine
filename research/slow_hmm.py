"""Slow (background) regime HMM on weekly SPX data, price only, since 1950.

Features per week (Friday close):
  ret_4w   4-week log return
  lvol_13w log of 13-week realized vol of daily returns (annualized)

Model: Gaussian HMM (full covariance) with 2 or 3 states, fitted on an
expanding window of weekly features (at least 10 years), refitted every 4 weeks,
best log-likelihood of 4 seeds. Features are z-scored with the window's own mean
and std. The risk-off state is the one with the highest mean volatility. The
label is the filtered probability of being in that state at the last week
(forward algorithm, no smoothing), so every value uses only past data.

Output: research/output/slow_hmm_<k>state.csv with weekly p_off and the label
(p_off > 0.5), indexed on each week's last trading day.

Usage:
    python research/slow_hmm.py [--states 2|3]
"""

import argparse
import logging
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
import pandas as pd

from lib import OUT, load

MIN_WEEKS = 520
REFIT_EVERY = 4
SEEDS = 4


def weekly_features(px: pd.Series) -> pd.DataFrame:
    r = np.log(px).diff()
    week = px.index.to_period("W-FRI")
    last_day = px.groupby(week).tail(1).index
    vol13 = r.rolling(63).std() * np.sqrt(252)
    f = pd.DataFrame({
        "ret_4w": np.log(px).diff(20),
        "lvol_13w": np.log(vol13),
    }).loc[last_day].dropna()
    return f


def fit_window(task):
    end_date, X, k = task
    warnings.filterwarnings("ignore")
    logging.getLogger("hmmlearn").setLevel(logging.ERROR)
    from hmmlearn.hmm import GaussianHMM

    mu, sd = X.mean(axis=0), X.std(axis=0)
    Z = (X - mu) / sd
    best = None
    for seed in range(SEEDS):
        try:
            m = GaussianHMM(n_components=k, covariance_type="full", n_iter=300, tol=1e-4,
                            random_state=seed, min_covar=1e-3).fit(Z)
            ll = m.score(Z)
            if best is None or ll > best[0]:
                best = (ll, m)
        except Exception:
            pass
    if best is None:
        return end_date, np.nan, np.nan, np.nan
    m = best[1]
    vol_means = m.means_[:, 1] * sd[1] + mu[1]
    ret_means = m.means_[:, 0] * sd[0] + mu[0]
    off = int(np.argmax(vol_means))
    post = m.predict_proba(Z)[-1]  # forward-backward at the last point == filtered prob
    return end_date, float(post[off]), float(np.exp(vol_means[off])), float(ret_means[off])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--states", type=int, default=2)
    a = p.parse_args()

    f = weekly_features(load("spx"))
    X = f.values
    tasks = [(f.index[t], X[: t + 1], a.states)
             for t in range(MIN_WEEKS - 1, len(f))
             if (t - (MIN_WEEKS - 1)) % REFIT_EVERY == 0 or t == len(f) - 1]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as ex:
        res = list(ex.map(fit_window, tasks, chunksize=8))
    print(f"{len(tasks)} expanding-window fits ({a.states} states) in {time.time() - t0:.0f}s")

    out = pd.DataFrame(res, columns=["date", "p_off", "off_state_vol", "off_state_ret4w"]).set_index("date")
    # between refits, carry the last fitted model's label forward (causal)
    out = out.reindex(f.index[f.index >= out.index[0]]).ffill()
    out["risk_off"] = (out["p_off"] > 0.5).astype(int)
    out.to_csv(OUT / f"slow_hmm_{a.states}state.csv")
    print(out["risk_off"].resample("YE").mean().round(2).to_string())


if __name__ == "__main__":
    main()
