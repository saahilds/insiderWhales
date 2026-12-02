# insiderWhales

A reproducible Python research framework that tests whether publicly disclosed US corporate insider purchases and sales (SEC Forms 3, 4 and 5) can produce statistically significant, risk-adjusted excess returns after realistic costs and delays.

This is a research tool only. It does not trade, and negative findings are valid outcomes.

## Status

Milestone 1 (data feasibility) is complete; Milestone 2 (end-to-end prototype on 2012–2022) is in progress. See [PROGRESS.md](PROGRESS.md) for the checklist and [RESEARCH.md](RESEARCH.md) for decisions, data limitations and open issues.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
uv sync
cp .env.example .env      # then set SEC_USER_AGENT to your name and email
uv run insider-whales --help
uv run pytest             # offline test suite
```

SEC requests are identified with `SEC_USER_AGENT` and limited to at most 5 requests per second, as EDGAR's fair-access policy requires.

## Running the SEC ingest

```bash
uv run insider-whales ingest-sec --start 2012q1 --end 2026q3
```

This downloads, stages, timestamps, normalizes and audits every quarter in the range. It is safe to interrupt (Ctrl-C or kill) and rerun with the same arguments: unchanged downloads are skipped by hash, finished quarters by input fingerprint, and acceptance times are only fetched for filings that do not have one yet. Needs roughly 3 GB of disk and 4 GB of memory.

## Building the security master and downloading prices

```bash
uv run insider-whales build-universe          # security master, universe, candidate symbols
uv run insider-whales fetch-prices --sample 300   # representative subset (deterministic)
uv run insider-whales fetch-prices --all      # every candidate symbol, 2011-01-01 to 2026-09-30
uv run insider-whales coverage                # event-level price status and coverage report
```

`fetch-prices` is resumable: rerun the same command to continue. Symbols with a final outcome (prices written, or Yahoo has no history) are skipped, throttled or timed-out ones are retried, and it stops with exit code 3 if Yahoo keeps throttling. Add `--retry-missing` to ask again for symbols with no history. Progress is in `data/manifests/price_fetch_yfinance.jsonl`; raw responses are cached in `data/raw/prices/yfinance/`. Expect roughly 12,800 symbols and about 1.5 hours at 3 workers on a home connection. If a run slows to a crawl (timeouts of 10 s with no bytes), stop it and rerun; a fresh process recovers.

## Fundamentals, benchmarks and features

```bash
uv run insider-whales build-fundamentals   # shares outstanding and annual financials (SEC companyfacts)
uv run insider-whales fetch-benchmarks     # SPY, IWM, MDY and the sector SPDR ETFs
uv run insider-whales build-features       # point-in-time features and development-period outcomes
```

Feature definitions and coverage: `docs/data/features.md`.

```bash
uv run insider-whales research-universe     # assign every event to a research tier (1, 2, 3, 0)
```

Writes `data/processed/features/event_tiers.parquet` and `docs/data/research-universe.md`. Tier 1 (research-ready) is the only set used to size portfolios and choose strategies; rules and counts are in that document.

## Event study

```bash
uv run insider-whales build-sectors        # SIC code to sector ETF per issuer (SEC submissions archive)
uv run insider-whales event-study          # baseline purchase/sale study on 2015-2020
```

Writes event tables to `data/processed/event_study/`, CSVs to `reports/event_study/` and the write-up `docs/results/event-study-baseline.md`. Results are exploratory and survivor-only; the study never reads prices after 2020-12-31.

## Strategies

```bash
uv run insider-whales signals                      # S0-S7 signals on the development split
uv run insider-whales signals --strategy S2        # one strategy or kind
```

Strategies are configured in `configs/strategies.yaml` and implement `insider_whales.strategies.base.Strategy`: they see only point-in-time event features and return timestamped, explainable signals (`data/processed/signals/signals_<split>.parquet`, counts in `docs/results/strategy-signals-<split>.md`). Signals come from Tier 1 events whose price history spans the strategy's own holding period. The validation split needs `--allow-validation`; the final-test split stays locked until `configs/frozen/frozen.lock` exists.

## Portfolio backtest

```bash
uv run insider-whales backtest --strategy S0_naive_buying
uv run insider-whales backtest --strategy S1_meaningful_buying --exit-rule stop_loss
uv run insider-whales backtest --strategy S2_cluster_buying --cost-bps 50 --max-positions 10
```

Cash-only long portfolio over Tier 1 signals: whole shares, position/sector/ADV caps, 25 bps round-trip costs by default (half entry / half exit), rejection log. Exit rules: `fixed_holding` (baseline), `opposing_signal`, `stop_loss`, `profit_target`. Needs the local price tree under `data/processed/prices/`. Results are exploratory / survivor-only; cash earns 0% in the baseline.

## Benchmarks, factors and placebos

```bash
uv run insider-whales fetch-factors          # Ken French FF5 + momentum daily (cached)
uv run insider-whales robustness --strategy S0_naive_buying
uv run insider-whales robustness --strategy S0_naive_buying --by-regime
```

Compares a strategy's equity curve and event returns to SPY / exposure-matched / equal-weight universe benchmarks, runs FF5+Mom regressions, and reports placebos (permuted returns, random sector controls, plan-status buckets). `--by-regime` adds per-regime alpha / residual-IR tables (Option C; thin cells INCONCLUSIVE). Exploratory / survivor-only.

## Sensitivity and experiment registry

```bash
uv run insider-whales sensitivity --strategy S0_naive_buying
uv run insider-whales sensitivity --strategy S2_cluster_buying --alpha 0.05
```

One-parameter-at-a-time grid from the spec; every configuration (including thin/failed) appends to `data/processed/experiment_registry.jsonl`. Benjamini–Hochberg FDR is applied across the whole registry.

## Validation and freeze (Milestone 3 checkpoint)

```bash
uv run insider-whales validate --freeze   # candidates: configs/frozen/*.yaml (no lock)
uv run insider-whales freeze              # after Saahil approves: writes frozen.lock
```

`validate --freeze` writes freeze **candidates** and `docs/results/validation-checkpoint.md`. **STOP:** Saahil must approve, then run `freeze` to write `frozen.lock` (opens final-test in code). Do not compute any 2023+ returns until he says so.

## Recommendation (Milestone 5)

```bash
uv run insider-whales fit-s8     # development-only S8 weights → configs/s8_weights.yaml
uv run insider-whales signals --strategy S8_combined_signal --split final_test
uv run insider-whales backtest --strategy S8_combined_signal --split final_test
uv run insider-whales viability  # PASS/PROMISING/INCONCLUSIVE/FAIL + docs/results/viability-recommendation.md
```

S8 never re-fits on validation or final-test. Results stay labelled exploratory / survivor-only.

## Regime-stratified reports (Option C)

Calendar train/val/final-test splits and `frozen.lock` stay unchanged. Regime labels reinterpret existing artefacts:

```bash
uv run insider-whales regimes                              # list regime windows
uv run insider-whales signals --split development --by-regime
uv run insider-whales backtest --strategy S0_naive_buying --by-regime
uv run insider-whales robustness --strategy S0_naive_buying --by-regime
```

Thin regime cells keep the 300-signal / 100-issuer sample bar (reported as INCONCLUSIVE / empty). Factor residual-IR cells with fewer than 40 overlapping days are likewise INCONCLUSIVE. Still exploratory / survivor-only.

## Report, pipeline and run manifest

```bash
uv run insider-whales report                # reports/report.html: data quality, price coverage, event study
uv run insider-whales pipeline              # every step end to end, then reports/run_manifest.json
uv run insider-whales pipeline --offline    # skip the network steps (SEC ingest, prices, benchmarks)
uv run insider-whales pipeline --start build-features
uv run insider-whales verify-determinism    # run the offline analysis steps twice and compare every output
```

Pipeline steps, in order: `ingest-sec`, `build-universe`, `fetch-prices --all`, `fetch-benchmarks`, `build-fundamentals`, `build-sectors`, `coverage`, `build-features`, `research-universe`, `event-study`, `signals`, `report`. Network steps are resumable and skip cached work; a failed step stops the run and the manifest still records it. `reports/run_manifest.json` holds the git commit, package, Python and Polars versions, seed, config and config hash, SEC data versions, per-step status and timings, and content digests of every analysis output. It is the only file with wall-clock time. The report contains no timestamps, so identical inputs give an identical file.

## Layout

```
configs/                 YAML configuration (base, strategies, watchlist)
data/                    raw/, staging/, processed/, manifests/ (git-ignored)
src/insider_whales/      package: ingestion, normalization, features, strategies,
                         backtesting, evaluation, reporting, io, cli
tests/                   offline unit and integration tests on synthetic data
docs/                    schema notes and validation records
reports/                 generated reports (git-ignored)
```

## Data limitations

Price data is free (yfinance), which has no history for delisted or acquired companies. Every result built on it is labelled **exploratory / survivor-only** and is not suitable for final profitability conclusions. Details are in [RESEARCH.md](RESEARCH.md).
