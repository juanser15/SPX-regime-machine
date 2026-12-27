"""Up-market and down-market beta of the VRP HMM strategy vs SPX, by period and rolling.

Up beta   = slope of strategy returns on SPX returns, using only SPX-up periods.
Down beta = same on SPX-down periods.
A good timing strategy has down beta < up beta (convexity). Capture ratios
(strategy mean / SPX mean on up and down periods) are reported alongside.

Computed on daily returns and on monthly returns. Daily betas of a 0/1 switching
strategy are close to "share of up (down) days invested"; monthly betas show
whether the switching actually avoided the bad months.

Needs research/output/hmm_labels_<variant>_step1.csv from hmm_90s_test.py.

Usage:
    python research/updown_beta.py [--variant vix|vxo]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hmm_90s_test import OUT, PERIODS, backtest, load_csv  # noqa: E402

ROLL_DAYS = 252
ROLL_MONTHS = 36


def updown(strat: pd.Series, mkt: pd.Series) -> dict:
    out = {}
    for side, mask in (("up", mkt > 0), ("down", mkt < 0)):
        s, m = strat[mask], mkt[mask]
        out[f"{side}_beta"] = np.polyfit(m, s, 1)[0] if len(m) > 2 else np.nan
        out[f"{side}_capture"] = s.mean() / m.mean() if len(m) else np.nan
        out[f"n_{side}"] = int(mask.sum())
    out["beta"] = np.polyfit(mkt, strat, 1)[0]
    out["beta_spread"] = out["up_beta"] - out["down_beta"]
    return out


def rolling_updown(strat: pd.Series, mkt: pd.Series, window: int) -> pd.DataFrame:
    def slope(s, m):
        if len(m) < 5 or m.var() == 0:
            return np.nan
        return ((m - m.mean()) * (s - s.mean())).sum() / ((m - m.mean()) ** 2).sum()

    rows = []
    for i in range(window, len(mkt) + 1):
        s, m = strat.iloc[i - window:i], mkt.iloc[i - window:i]
        up, dn = m > 0, m < 0
        rows.append((mkt.index[i - 1], slope(s[up], m[up]), slope(s[dn], m[dn])))
    return pd.DataFrame(rows, columns=["date", "up_beta", "down_beta"]).set_index("date")


def by_period(strat: pd.Series, mkt: pd.Series, monthly: bool) -> pd.DataFrame:
    rows = []
    for name, s, e in PERIODS:
        x_s, x_m = strat.loc[s:e], mkt.loc[s:e]
        if len(x_m) < (24 if monthly else 100):
            continue
        rows.append({"period": name, **updown(x_s, x_m)})
    return pd.DataFrame(rows).set_index("period")


def plot(roll_d: pd.DataFrame, roll_m: pd.DataFrame, tag: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    for a, r, title in (
        (ax[0], roll_d, f"Rolling {ROLL_DAYS}-day up/down beta (daily returns)"),
        (ax[1], roll_m, f"Rolling {ROLL_MONTHS}-month up/down beta (monthly returns)"),
    ):
        a.plot(r["up_beta"], color="#216e54", lw=1.1, label="up-market beta")
        a.plot(r["down_beta"], color="#a8322d", lw=1.1, label="down-market beta")
        a.fill_between(r.index, r["up_beta"], r["down_beta"], where=r["up_beta"] >= r["down_beta"],
                       color="#216e54", alpha=0.12, interpolate=True)
        a.fill_between(r.index, r["up_beta"], r["down_beta"], where=r["up_beta"] < r["down_beta"],
                       color="#a8322d", alpha=0.15, interpolate=True)
        a.axhline(1, color="k", lw=0.5, ls=":")
        a.axvline(pd.Timestamp("2007-01-01"), color="#c28b2c", ls=":", lw=1.5)
        a.set_ylim(-0.3, 1.4)
        a.set_title(title + " — green: down beta below up beta (good)")
        a.legend(loc="lower left", frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / f"updown_beta_{tag}.png", dpi=110)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=["vix", "vxo"], default="vix")
    a = p.parse_args()
    tag = f"{a.variant}_step1"

    spx = load_csv("spx")
    lab = pd.read_csv(OUT / f"hmm_labels_{tag}.csv", index_col=0, parse_dates=True)
    bt = backtest(spx, lab["risk_off"]).loc["1992-01-01":]
    d_s, d_m = bt["strat"], bt["bench"]
    m_s = (1 + d_s).resample("ME").prod() - 1
    m_m = (1 + d_m).resample("ME").prod() - 1

    pd.set_option("display.width", 250, "display.max_columns", 30)
    daily = by_period(d_s, d_m, monthly=False)
    monthly = by_period(m_s, m_m, monthly=True)
    cols = ["beta", "up_beta", "down_beta", "beta_spread", "up_capture", "down_capture"]
    print(f"=== daily returns ({tag}) ===")
    print(daily[cols].round(2))
    print(f"\n=== monthly returns ({tag}) ===")
    print(monthly[cols + ["n_up", "n_down"]].round(2))
    daily.round(3).to_csv(OUT / f"updown_daily_{tag}.csv")
    monthly.round(3).to_csv(OUT / f"updown_monthly_{tag}.csv")

    roll_d = rolling_updown(d_s, d_m, ROLL_DAYS)
    roll_m = rolling_updown(m_s, m_m, ROLL_MONTHS)
    for name, r in (("daily", roll_d), ("monthly", roll_m)):
        share = (r["down_beta"] < r["up_beta"]).mean() * 100
        print(f"rolling {name}: down beta < up beta in {share:.0f}% of windows")
    plot(roll_d, roll_m, tag)


if __name__ == "__main__":
    main()
