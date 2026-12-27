"""Compare SPX volatility, VIX and the variance risk premium across market eras.

Question: was the 1990s structurally different from later decades, so that an
HMM fit on the full sample (or on post-2000 data) should not be expected to
behave the same there?

Usage:
    python research/era_vol_study.py            # downloads from Yahoo via yfinance
    python research/era_vol_study.py --offline  # uses data/*.csv cached earlier
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "research" / "output"

TICKERS = {"spx": "^GSPC", "vix": "^VIX"}
# VXO = the original (pre-2003) VIX: S&P 100 options, ATM only, Black-Scholes based.
# Yahoo no longer serves it, so it comes from FRED.
FRED = {"vxo": "VXOCLS"}
ANN = 252
RV_WINDOW = 21  # one month of trading days, matching VIX's 30 calendar-day horizon

ERAS = [
    ("1990-1994 early 90s", "1990-01-01", "1994-12-31"),
    ("1995-1999 dot-com bull", "1995-01-01", "1999-12-31"),
    ("2000-2002 dot-com bust", "2000-01-01", "2002-12-31"),
    ("2003-2007 pre-GFC", "2003-01-01", "2007-06-30"),
    ("2007-2009 GFC", "2007-07-01", "2009-06-30"),
    ("2009-2019 post-GFC / QE", "2009-07-01", "2019-12-31"),
    ("2020-2021 Covid", "2020-01-01", "2021-12-31"),
    ("2022-today", "2022-01-01", None),
]


def load(offline: bool) -> pd.DataFrame:
    DATA.mkdir(exist_ok=True)
    frames = {}
    for name, ticker in TICKERS.items():
        path = DATA / f"{name}.csv"
        if offline:
            s = pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0]
        else:
            import yfinance as yf

            raw = yf.download(ticker, start="1950-01-01", auto_adjust=False, progress=False)
            if raw.empty:
                print(f"warning: no data for {ticker}")
                continue
            s = raw["Close"].squeeze().rename(name)
            s.to_csv(path)
        frames[name] = s.rename(name)
    for name, series in FRED.items():
        path = DATA / f"{name}.csv"
        if offline:
            s = pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0]
        else:
            url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"
            s = pd.read_csv(url, index_col=0, parse_dates=True, na_values=".").iloc[:, 0].dropna()
            s.to_csv(path)
        frames[name] = s.rename(name)
    return pd.concat(frames.values(), axis=1, sort=True)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame(index=df.index)
    f["spx"] = df["spx"]
    f["ret"] = np.log(df["spx"]).diff()
    # Realized vol in VIX units (annualized %), trailing and forward 21 days.
    rv = f["ret"].rolling(RV_WINDOW).std() * np.sqrt(ANN) * 100
    f["rv_trail"] = rv
    f["rv_fwd"] = rv.shift(-RV_WINDOW)
    f["vix"] = df.get("vix")
    f["vxo"] = df.get("vxo")
    # VRP: implied minus realized. Ex-post uses the realized vol over the window VIX
    # was actually pricing; ex-ante uses only data known on the day.
    f["vrp_expost"] = f["vix"] - f["rv_fwd"]
    f["vrp_exante"] = f["vix"] - f["rv_trail"]
    # Same in variance terms, which is what a variance swap actually pays.
    f["vrp_var_expost"] = f["vix"] ** 2 - f["rv_fwd"] ** 2
    peak = f["spx"].cummax()
    f["drawdown"] = f["spx"] / peak - 1
    return f


def era_table(f: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for label, start, end in ERAS:
        x = f.loc[start:end]
        if x["ret"].dropna().empty:
            continue
        r = x["ret"].dropna()
        rv_daily = r.std() * np.sqrt(ANN) * 100
        rows.append(
            {
                "era": label,
                "days": len(r),
                "ann_return_%": r.mean() * ANN * 100,
                "realized_vol_%": rv_daily,
                "sharpe_0rf": r.mean() / r.std() * np.sqrt(ANN),
                "skew": r.skew(),
                "excess_kurt": r.kurt(),
                "pct_days_|r|>2%": (r.abs() > 0.02).mean() * 100,
                "ret_autocorr_lag1": r.autocorr(1),
                "absret_autocorr_lag1": r.abs().autocorr(1),  # vol clustering
                "vix_mean": x["vix"].mean(),
                "vix_median": x["vix"].median(),
                "vix_min": x["vix"].min(),
                "vix_max": x["vix"].max(),
                "vxo_mean": x["vxo"].mean(),
                "rv21_mean": x["rv_trail"].mean(),
                "vrp_expost_mean": x["vrp_expost"].mean(),
                "vrp_expost_median": x["vrp_expost"].median(),
                "pct_days_vrp<0": (x["vrp_expost"].dropna() < 0).mean() * 100,
                "vix/rv_fwd_median": (x["vix"] / x["rv_fwd"]).median(),
                "corr(ret,dVIX)": r.corr(x["vix"].diff()),  # leverage / spot-vol effect
                "max_drawdown_%": ((x["spx"] / x["spx"].cummax()) - 1).min() * 100,
            }
        )
    return pd.DataFrame(rows).set_index("era")


def vix_regime_mix(f: pd.DataFrame) -> pd.DataFrame:
    """Share of days in fixed VIX buckets per era: a quick view of what regimes an
    HMM would even get to see in each period."""
    bins = [0, 12, 16, 20, 25, 30, 40, 200]
    labels = ["<12", "12-16", "16-20", "20-25", "25-30", "30-40", ">40"]
    out = {}
    for label, start, end in ERAS:
        v = f.loc[start:end, "vix"].dropna()
        if v.empty:
            continue
        out[label] = pd.cut(v, bins, labels=labels).value_counts(normalize=True).sort_index() * 100
    return pd.DataFrame(out).T.round(1)


def plots(f: pd.DataFrame) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(4, 1, figsize=(13, 13), sharex=True)
    ax[0].semilogy(f["spx"], lw=0.8, color="k")
    ax[0].set_title("S&P 500 (log)")
    ax[1].plot(f["vix"], lw=0.6, label="VIX")
    ax[1].plot(f["vxo"], lw=0.6, alpha=0.6, label="VXO (old method)")
    ax[1].plot(f["rv_trail"], lw=0.6, alpha=0.7, label="21d realized vol")
    ax[1].set_ylim(0, 90)
    ax[1].legend(loc="upper left")
    ax[1].set_title("Implied vs realized vol")
    vrp = f["vrp_expost"].rolling(126).mean()
    ax[2].plot(vrp, lw=0.8, color="tab:purple")
    ax[2].axhline(0, color="k", lw=0.5)
    ax[2].set_title("VRP ex-post (VIX - next-21d RV), 6m rolling mean")
    ax[3].fill_between(f.index, f["drawdown"] * 100, 0, color="tab:red", alpha=0.4)
    ax[3].set_title("SPX drawdown %")
    for a in ax:
        for _, start, _ in ERAS[1:]:
            a.axvline(pd.Timestamp(start), color="grey", lw=0.4, ls="--")
    fig.tight_layout()
    fig.savefig(OUT / "eras_overview.png", dpi=110)

    # Distribution of VIX by era
    fig, ax = plt.subplots(figsize=(12, 5))
    data, names = [], []
    for label, start, end in ERAS:
        v = f.loc[start:end, "vix"].dropna()
        if not v.empty:
            data.append(v.values)
            names.append(label.split(" ", 1)[0])
    ax.boxplot(data, tick_labels=names, showfliers=False)
    ax.set_title("VIX distribution by era (whiskers 1.5 IQR, outliers hidden)")
    fig.tight_layout()
    fig.savefig(OUT / "vix_by_era.png", dpi=110)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--offline", action="store_true")
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    df = load(args.offline)
    print("coverage:")
    for c in df:
        s = df[c].dropna()
        print(f"  {c}: {s.index.min().date()} -> {s.index.max().date()} ({len(s)} rows)")

    f = build_features(df)
    table = era_table(f)
    mix = vix_regime_mix(f)
    overlap = f[["vix", "vxo"]].dropna()
    vix_vxo = {
        "overlap_start": overlap.index.min().date() if len(overlap) else None,
        "corr": overlap["vix"].corr(overlap["vxo"]) if len(overlap) else None,
        "mean_vxo_minus_vix": (overlap["vxo"] - overlap["vix"]).mean() if len(overlap) else None,
    }

    pd.set_option("display.width", 200, "display.max_columns", 50)
    print("\n=== Era statistics ===")
    print(table.round(2).T)
    print("\n=== % of days in each VIX bucket ===")
    print(mix)
    print("\n=== VIX vs VXO (old methodology) ===")
    print(vix_vxo)

    table.round(3).to_csv(OUT / "era_stats.csv")
    mix.to_csv(OUT / "vix_bucket_mix.csv")
    plots(f)
    print(f"\nsaved tables and charts to {OUT}")


if __name__ == "__main__":
    main()
