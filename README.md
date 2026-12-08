# HW4: Who Should Be in the Room

16-number vectors for 197 stocks and 200 investors; the bank scores a pair by their cosine.
The method is described in `design.md`.

## Reproduce the tables (offline)

Put the four supplied files in `data/` next to `make_vectors.py`, then

```
python make_vectors.py                          # writes stocks.csv and managers.csv
python check_tables.py stocks.csv managers.csv  # format check (supplied by the course)
```

Needs Python 3 with numpy, pandas and pyarrow. Only `data/` and `external.parquet` are read; the
computation is closed-form float64 linear algebra with no random numbers.

## Files

| File | Role |
|---|---|
| `make_vectors.py` | builds the two tables from `data/` and `external.parquet` |
| `external.parquet` | everything brought in from outside, each row dated and with its EDGAR source URL: business descriptions of each stock's filing, their embeddings from approved models, dated SIC codes, 13F cover-page totals |
| `stocks.csv`, `managers.csv` | the submitted vectors |
| `backtest.py`, `experiments.py` | time-honest 2025 versions of Tests 1-3 and the experiments behind the design (`python experiments.py ablations models dims`) |
| `robustness.py` | how firm that evidence is: early against late listings, reused windows, bootstrap intervals, dropping each listing, Test 3 by popularity group and on a separate quarter, nearby settings (`python robustness.py`) |
| `fetch_edgar.py`, `fetch_13f_cover.py`, `run_fetch.py` | online, run once: download the dated filings from SEC EDGAR (set `SEC_USER_AGENT` to your name and email first) |
| `extract_text.py`, `embed_texts.py`, `build_external.py` | turn the downloads into `external.parquet` (embeddings run locally with the approved models at the pinned revisions) |
