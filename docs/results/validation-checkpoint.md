# Validation checkpoint: 2021-01-01 to 2022-12-31

> **Exploratory, survivor-only.** Free yfinance prices. **STOP for Saahil:** approve the frozen set before anyone computes 2023+ returns (Milestone 4 / final-test).

## Status

Validation-period Tier 1 signals were available locally; classifications below use those counts (and return metrics when supplied).

## Verdicts

| Strategy | Verdict | Signals | Issuers | Reasons |
|---|---|---|---|---|
| S0_naive_buying | **PROMISING** | 3,592 | 886 | sample bar met; returns not supplied for this split |
| S1_meaningful_buying | **PROMISING** | 1,193 | 541 | sample bar met; returns not supplied for this split |
| S2_cluster_buying | **PROMISING** | 359 | 241 | sample bar met; returns not supplied for this split |
| S3_opportunistic_buying | **PROMISING** | 1,204 | 628 | sample bar met; returns not supplied for this split |
| S4A_no_fundamental_filter | **PROMISING** | 944 | 392 | sample bar met; returns not supplied for this split |
| S4B_positive_fcf | **PROMISING** | 443 | 217 | sample bar met; returns not supplied for this split |
| S4C_positive_fcf_and_revenue_growth | **PROMISING** | 335 | 164 | sample bar met; returns not supplied for this split |
| S5_high_conviction | **INCONCLUSIVE** | 146 | 96 | below go/no-go sample bar (300 signals / 100 issuers); got 146 / 96 |
| S6_successful_insiders | **INCONCLUSIVE** | 235 | 69 | below go/no-go sample bar (300 signals / 100 issuers); got 235 / 69 |
| S7_unusual_selling | **PROMISING** | 1,147 | 618 | sample bar met; returns not supplied for this split |
| S7N_naive_selling | **PROMISING** | 23,690 | 1,560 | sample bar met; returns not supplied for this split |

Go/no-go sample bar: 300 signals and 100 issuers. S5 is expected to be **INCONCLUSIVE** when thin; that is reported, not loosened. S1B (discretionary-only) is never tuned on development/validation and is not in the freeze set.

## Freeze

Wrote freeze **candidates** (`configs/frozen/*.yaml`, `frozen.candidate.json`, lock_hash `6a396824ec3a…`, 11 strategies). Final-test stays locked until Saahil approves and someone runs `uv run insider-whales freeze`.

## What this does not do

- No 2023+ returns, outcomes, or portfolio results.
- No Milestone 4 / out-of-sample evaluation.
- No paid data; every number stays labelled exploratory / survivor-only.
