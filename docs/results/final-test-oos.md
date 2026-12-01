# Final-test out-of-sample (Milestone 4)

> **Exploratory, survivor-only.** Free yfinance prices; delisted names mostly absent. Frozen configs from `configs/frozen/frozen.lock`. Results are the first look at 2023–2026Q3 after freeze — recorded as untouched OOS. Anything run after this write-up is post-hoc.

Window: **2023-01-01 to 2026-09-30**. Data cutoff: 2026Q3 SEC + prices through 2026-09-30. Generated on Saahil's MacBook after freeze (#20).

## What was run

1. Extended SEC ingest through `2026q3` and prices through `2026-09-30` (resume-aware).
2. Rebuilt coverage, features, and research-universe with the final-test cutoff (previously hard-capped at 2022-12-31).
3. `insider-whales signals --split final_test`
4. Portfolio backtests for each freeze-set strategy (`fixed_holding`, baseline costs/limits).

Development outcome censoring for history features is unchanged (exits after 2020-12-31 stay null).

## Tier 1 signal counts (final-test)

| Strategy | Signals | Issuers |
|---|---|---|
| S0_naive_buying | 7,427 | 1,342 |
| S1_meaningful_buying | 2,569 | 944 |
| S2_cluster_buying | 882 | 523 |
| S3_opportunistic_buying | 2,793 | 1,058 |
| S4A_no_fundamental_filter | 2,586 | 825 |
| S4B_positive_fcf | 1,388 | 507 |
| S4C_positive_fcf_and_revenue_growth | 848 | 328 |
| S5_high_conviction | 314 | 218 |
| S6_successful_insiders | 397 | 79 |
| S7_unusual_selling | 2,793 | 980 |
| S7N_naive_selling | 48,604 | 1,979 |

S6 issuers (79) remain below the 100-issuer go/no-go bar on this split alone. Full tables: `strategy-signals-final_test.md`.

## Portfolio total returns (final-test, fixed_holding)

Cash-only long simulator; 25 bps round-trip; position/sector/ADV caps. **Not** a claim of tradable alpha.

| Strategy | Total return | Buys | Rejected |
|---|---|---|---|
| S0_naive_buying | +25.86% | 57 | 7,370 |
| S1_meaningful_buying | +12.60% | 47 | 2,522 |
| S2_cluster_buying | +17.40% | 55 | 827 |
| S3_opportunistic_buying | +1.06% | 47 | 2,746 |
| S4A_no_fundamental_filter | +41.99% | 45 | 2,541 |
| S4B_positive_fcf | +2.72% | 42 | 1,346 |
| S4C_positive_fcf_and_revenue_growth | +16.97% | 42 | 806 |
| S5_high_conviction | +7.07% | 55 | 259 |
| S6_successful_insiders | +3.68% | 50 | 347 |
| S7N_naive_selling | +60.48% | 53 | 48,551 |
| S7_unusual_selling | +87.30% | 50 | 2,743 |

Per-strategy notes: `portfolio-*-final_test-fixed_holding.md`. S7* portfolio runs use the same long cash simulator as purchases (sell strategies' long-side uses / exploratory short reading); interpret with care.

## Contrast with validation (2021–2022)

On validation, most purchase strategies lost money under the same simulator; S2 / S7N / S3 were the only positive total returns. Final-test purchase strategies are mostly positive here — survivor-only Yahoo prices and a different regime. Do not average the two windows into a single edge estimate without a pre-registered plan.

## Not done (Milestone 5)

- S8 combined signal
- Formal PASS/PROMISING/INCONCLUSIVE/FAIL vs go/no-go on OOS with factor/placebo/FDR package
- Final viability write-up
