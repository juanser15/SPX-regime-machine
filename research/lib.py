"""Shared data loading, signals and backtest helpers for the trend x HMM study.

Every signal is a 0/1 series (1 = risk-on) computed from data known at the close
of day t. The backtest applies it with LAG_BARS of delay, so nothing uses
same-day information.

Return basis: SPX price index (dividends are left out for both the strategy and
buy & hold, so the comparison is like for like), with cash earning the 3-month
T-bill when out of the market. This basis is available from 1955.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "research" / "output"

LAG_BARS = 2
COST_BPS = 5.0
ANN = 252

ERAS = [
    ("1955-1969 postwar", "1955-01-01", "1969-12-31"),
    ("1970-1982 stagflation", "1970-01-01", "1982-12-31"),
    ("1983-1991", "1983-01-01", "1991-12-31"),
    ("1992-1999", "1992-01-01", "1999-12-31"),
    ("2000-2002 dot-com bust", "2000-01-01", "2002-12-31"),
    ("2003-2006", "2003-01-01", "2006-12-31"),
    ("2007-2012 GFC/euro", "2007-01-01", "2012-12-31"),
    ("2013-2018", "2013-01-01", "2018-12-31"),
    ("2019-today", "2019-01-01", None),
    ("1955-today", "1955-01-01", None),
    ("1992-2006", "1992-01-01", "2006-12-31"),
    ("2007-today", "2007-01-01", None),
]


def load(name: str) -> pd.Series:
    s = pd.read_csv(DATA / f"{name}.csv", index_col=0, parse_dates=True).iloc[:, 0]
    s = pd.to_numeric(s, errors="coerce").dropna()
    return s[~s.index.duplicated()].sort_index().rename(name)


def base_frame() -> pd.DataFrame:
    """SPX close plus aligned daily cash return, VIX, credit spread, curve, HMM label."""
    spx = load("spx")
    df = pd.DataFrame({"spx": spx})
    df["ret"] = df["spx"].pct_change()
    tb = load("tbill3m").reindex(df.index).ffill()
    df["cash"] = tb / 100.0 / ANN
    for n in ("vix", "baa10y", "t10y3m"):
        df[n] = load(n).reindex(df.index).ffill(limit=5)
    hmm_path = OUT / "hmm_labels_vix_step1.csv"
    if hmm_path.exists():
        lab = pd.read_csv(hmm_path, index_col=0, parse_dates=True)
        df["hmm_off"] = lab["risk_off"].reindex(df.index)
        df["hmm_p_off"] = lab["p_off"].reindex(df.index)
    return df


# ----------------------------------------------------------------------------------
# Signals (1 = risk-on). NaN until enough history exists.
# ----------------------------------------------------------------------------------
def _valid(cond: pd.Series, ready: pd.Series) -> pd.Series:
    return cond.astype(float).where(ready)


def sig_sma(px: pd.Series, n: int = 200) -> pd.Series:
    sma = px.rolling(n).mean()
    return _valid(px > sma, sma.notna())


def sig_sma_band(px: pd.Series, n: int = 200, band: float = 0.02) -> pd.Series:
    """Price vs SMA with hysteresis: switch off below SMA*(1-band), back on above SMA*(1+band)."""
    sma = px.rolling(n).mean()
    out = np.full(len(px), np.nan)
    state = np.nan
    for i, (p, m) in enumerate(zip(px.values, sma.values)):
        if np.isnan(m):
            continue
        if np.isnan(state):
            state = 1.0 if p > m else 0.0
        elif state == 1.0 and p < m * (1 - band):
            state = 0.0
        elif state == 0.0 and p > m * (1 + band):
            state = 1.0
        out[i] = state
    return pd.Series(out, index=px.index)


def sig_sma_cross(px: pd.Series, fast: int = 50, slow: int = 200) -> pd.Series:
    f, s = px.rolling(fast).mean(), px.rolling(slow).mean()
    return _valid(f > s, s.notna())


def sig_monthly_sma(px: pd.Series, months: int = 10) -> pd.Series:
    """Faber: month-end close vs 10-month SMA of month-end closes, held for the next month."""
    m = px.groupby(px.index.to_period("M")).tail(1)  # indexed on each month's last trading day
    sma = m.rolling(months).mean()
    return _valid(m > sma, sma.notna()).reindex(px.index).ffill()


def sig_tsmom(px: pd.Series, cash: pd.Series, n: int = 252) -> pd.Series:
    """Time-series momentum: n-day return above cash over the same n days."""
    r = px / px.shift(n) - 1
    c = (1 + cash.fillna(0)).rolling(n).apply(np.prod, raw=True) - 1
    return _valid(r > c, r.notna())


def sig_tsmom_vote(px: pd.Series) -> pd.Series:
    """Majority of 1, 3, 6, 12-month returns positive (at least 3 of 4)."""
    votes = sum((px / px.shift(n) - 1 > 0).astype(float) for n in (21, 63, 126, 252))
    return _valid(votes >= 3, px.shift(252).notna())


def sig_drawdown(px: pd.Series, limit: float = -0.10, window: int = 252) -> pd.Series:
    dd = px / px.rolling(window, min_periods=window).max() - 1
    return _valid(dd > limit, dd.notna())


def sig_credit(spread: pd.Series, n: int = 252) -> pd.Series:
    """Credit risk-on when the BAA-10Y spread is below its own trailing 1-year mean."""
    m = spread.rolling(n).mean()
    return _valid(spread < m, m.notna() & spread.notna())


def sig_curve(curve: pd.Series) -> pd.Series:
    """Risk-on when the 10Y-3M curve is not inverted."""
    return _valid(curve > 0, curve.notna())


def sig_hmm(df: pd.DataFrame) -> pd.Series:
    return (1.0 - df["hmm_off"]).where(df["hmm_off"].notna())


def sig_vrp_raw(df: pd.DataFrame, h: int = 21) -> pd.Series:
    """Plain VRP sign without the HMM: risk-on when VIX(t-21) > RV21(t)."""
    rv = np.log(df["spx"]).diff().rolling(h).std() * np.sqrt(ANN) * 100
    s = df["vix"].shift(h) - rv
    return _valid(s > 0, s.notna())


def trend_signals(df: pd.DataFrame) -> dict[str, pd.Series]:
    px = df["spx"]
    return {
        "SMA200": sig_sma(px, 200),
        "SMA200 +-2% band": sig_sma_band(px, 200, 0.02),
        "SMA50>SMA200": sig_sma_cross(px, 50, 200),
        "10-month SMA": sig_monthly_sma(px, 10),
        "TSMOM 12m": sig_tsmom(px, df["cash"], 252),
        "TSMOM vote 1/3/6/12m": sig_tsmom_vote(px),
        "Drawdown > -10%": sig_drawdown(px, -0.10),
        "Credit spread < 1y mean": sig_credit(df["baa10y"]),
        "Curve not inverted": sig_curve(df["t10y3m"]),
    }


# ----------------------------------------------------------------------------------
# Backtest and metrics
# ----------------------------------------------------------------------------------
def run(df: pd.DataFrame, expo: pd.Series, lag: int = LAG_BARS, cost_bps: float = COST_BPS) -> pd.DataFrame:
    """Exposure in [0, 1] decided at close t; earns ret from t+lag on. Cash earns T-bill."""
    e = expo.shift(lag)
    valid = e.notna() & df["ret"].notna()
    e = e[valid]
    r, c = df.loc[valid, "ret"], df.loc[valid, "cash"].fillna(0)
    de = e.diff().abs().fillna(e.abs())
    strat = e * r + (1 - e) * c - cost_bps / 1e4 * de
    return pd.DataFrame({"strat": strat, "bench": r, "expo": e, "trade": de, "cash": c})


def metrics(bt: pd.DataFrame) -> dict:
    s, b = bt["strat"], bt["bench"]
    yrs = len(s) / ANN
    eq_s, eq_b = (1 + s).cumprod(), (1 + b).cumprod()
    ex = s - bt["cash"]
    mm = (1 + bt[["strat", "bench"]]).resample("ME").prod() - 1
    up, dn = mm["bench"] > 0, mm["bench"] < 0

    def slope(mask):
        return np.polyfit(mm.loc[mask, "bench"], mm.loc[mask, "strat"], 1)[0] if mask.sum() > 3 else np.nan

    mdd = (eq_s / eq_s.cummax() - 1).min()
    cagr = eq_s.iloc[-1] ** (1 / yrs) - 1
    return {
        "CAGR_%": cagr * 100,
        "BH_CAGR_%": (eq_b.iloc[-1] ** (1 / yrs) - 1) * 100,
        "vol_%": s.std() * np.sqrt(ANN) * 100,
        "Sharpe_xs": ex.mean() / ex.std() * np.sqrt(ANN),
        "BH_Sharpe_xs": (b - bt["cash"]).mean() / (b - bt["cash"]).std() * np.sqrt(ANN),
        "MaxDD_%": mdd * 100,
        "BH_MaxDD_%": (eq_b / eq_b.cummax() - 1).min() * 100,
        "Calmar": cagr / abs(mdd) if mdd < 0 else np.nan,
        "invested_%": bt["expo"].mean() * 100,
        "trades_yr": bt["trade"].sum() / yrs,
        "up_beta": slope(up),
        "down_beta": slope(dn),
    }


def by_era(df: pd.DataFrame, expo: pd.Series, eras=ERAS, **kw) -> pd.DataFrame:
    bt = run(df, expo, **kw)
    rows = {}
    for name, s, e in eras:
        x = bt.loc[s:e]
        if len(x) < 0.9 * len(df.loc[s:e]) or len(x) < 200:
            continue
        rows[name] = metrics(x)
    return pd.DataFrame(rows).T


def forward_stats(df: pd.DataFrame, sig: pd.Series, horizon: int = 21) -> pd.DataFrame:
    """What happened after each state: forward return, vol and tail days over `horizon`
    sessions, starting LAG_BARS after the signal (the earliest it could be traded)."""
    r = df["ret"]
    fwd = pd.DataFrame(index=df.index)
    start = r.shift(-LAG_BARS)
    fwd["ret"] = (1 + start).rolling(horizon).apply(np.prod, raw=True).shift(-(horizon - 1)) - 1
    fwd["vol"] = start.rolling(horizon).std().shift(-(horizon - 1)) * np.sqrt(ANN)
    fwd["tails"] = (start <= -0.025).astype(float).rolling(horizon).sum().shift(-(horizon - 1))
    fwd["sig"] = sig
    fwd = fwd.dropna()
    g = fwd.groupby("sig")
    out = pd.DataFrame({
        "share_%": g.size() / len(fwd) * 100,
        f"fwd{horizon}_ret_ann_%": g["ret"].mean() * ANN / horizon * 100,
        f"fwd{horizon}_vol_%": g["vol"].mean() * 100,
        f"tail_days_per_{horizon}d": g["tails"].mean(),
        "P(fwd ret < -5%)_%": g["ret"].apply(lambda x: (x < -0.05).mean() * 100),
    })
    out.index = out.index.map({0.0: "risk-off", 1.0: "risk-on"})
    return out
