# Research

## era_vol_study.py

Compares SPX realized vol, VIX, VXO (old VIX methodology) and the variance risk
premium across market eras since 1990, to check whether the 1990s look like
later periods.

```
pip install yfinance pandas matplotlib
python research/era_vol_study.py            # download fresh data (Yahoo + FRED)
python research/era_vol_study.py --offline  # rerun on the CSVs in data/
```

Outputs go to `research/output/`: `era_stats.csv`, `vix_bucket_mix.csv`,
`eras_overview.png`, `vix_by_era.png`.
