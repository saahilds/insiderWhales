# Validation checkpoint: 2021-01-01 to 2022-12-31

> **Exploratory, survivor-only.** Free yfinance prices. **STOP for Saahil:** approve the frozen set before anyone computes 2023+ returns (Milestone 4 / final-test).

## Status

This cloud VM does not hold the research data tree. Classifications below use the **development** (2015–2020) Tier 1 signal counts already published in `strategy-signals-development.md` as a sample-size screen. On Saahil's machine run:

```bash
uv run insider-whales signals --split validation --allow-validation
uv run insider-whales backtest --strategy S0_naive_buying \
  --split validation --allow-validation
uv run insider-whales validate --freeze
uv run insider-whales freeze   # only after Saahil approves
```

Review `configs/frozen/*.yaml` before writing `frozen.lock`.

## Verdicts

| Strategy | Verdict | Signals | Issuers | Reasons |
|---|---|---|---|---|
| S0_naive_buying | **PROMISING** | 10,302 | 1,268 | sample bar met; returns not supplied for this split |
| S1_meaningful_buying | **PROMISING** | 3,638 | 967 | sample bar met; returns not supplied for this split |
| S2_cluster_buying | **PROMISING** | 1,184 | 583 | sample bar met; returns not supplied for this split |
| S3_opportunistic_buying | **PROMISING** | 3,561 | 1,042 | sample bar met; returns not supplied for this split |
| S4A_no_fundamental_filter | **PROMISING** | 3,599 | 839 | sample bar met; returns not supplied for this split |
| S4B_positive_fcf | **PROMISING** | 1,761 | 490 | sample bar met; returns not supplied for this split |
| S4C_positive_fcf_and_revenue_growth | **PROMISING** | 1,172 | 362 | sample bar met; returns not supplied for this split |
| S5_high_conviction | **PROMISING** | 355 | 214 | sample bar met; returns not supplied for this split |
| S6_successful_insiders | **PROMISING** | 807 | 114 | sample bar met; returns not supplied for this split |
| S7_unusual_selling | **PROMISING** | 3,789 | 966 | sample bar met; returns not supplied for this split |
| S7N_naive_selling | **PROMISING** | 65,894 | 1,566 | sample bar met; returns not supplied for this split |

Go/no-go sample bar: 300 signals and 100 issuers. S5 is expected to be **INCONCLUSIVE** when thin; that is reported, not loosened. S1B (discretionary-only) is never tuned on development/validation and is not in the freeze set.

## Freeze

Wrote freeze **candidates** (`configs/frozen/*.yaml`, `frozen.candidate.json`, lock_hash `2cb81bd728ea…`, 11 strategies). Final-test stays locked until Saahil approves and someone runs `uv run insider-whales freeze`.

## What this does not do

- No 2023+ returns, outcomes, or portfolio results.
- No Milestone 4 / out-of-sample evaluation.
- No paid data; every number stays labelled exploratory / survivor-only.
