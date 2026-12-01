# Final viability recommendation (Milestone 5)

> **Exploratory, survivor-only.** Free yfinance prices; delisted names mostly absent. Go/no-go thresholds are research decision rules, not guarantees of statistical significance. Do not blend validation (2021–2022) and final-test (2023–2026Q3) into one edge estimate.

Primary OOS window: **2023-01-01 → 2026-09-30**. Classifications use final-test sample size plus portfolio total return / equity-curve IR when a backtest artefact exists.

## Go/no-go summary (final-test)

| Strategy | Verdict | Signals | Issuers | Ann. return (port.) | IR (equity) | Notes |
|---|---|---|---|---|---|---|
| S0_naive_buying | **PROMISING** | 7,427 | 1,342 | 6.3% | 0.41 | IR 0.41 below 0.5 target |
| S1_meaningful_buying | **PROMISING** | 2,569 | 944 | 3.2% | 0.25 | IR 0.25 below 0.5 target |
| S2_cluster_buying | **PROMISING** | 882 | 523 | 4.4% | 0.31 | IR 0.31 below 0.5 target |
| S3_opportunistic_buying | **PROMISING** | 2,793 | 1,058 | 0.3% | 0.12 | ann excess 0.28% below 3% target; IR 0.12 below 0.5 target |
| S4A_no_fundamental_filter | **PASS** | 2,586 | 825 | 9.8% | 0.53 | meets sample bar and research targets |
| S4B_positive_fcf | **PROMISING** | 1,388 | 507 | 0.7% | 0.13 | ann excess 0.72% below 3% target; IR 0.13 below 0.5 target |
| S4C_positive_fcf_and_revenue_growth | **PROMISING** | 848 | 328 | 4.3% | 0.32 | IR 0.32 below 0.5 target |
| S5_high_conviction | **PROMISING** | 314 | 218 | 1.8% | 0.19 | ann excess 1.84% below 3% target; IR 0.19 below 0.5 target |
| S6_successful_insiders | **INCONCLUSIVE** | 397 | 79 | 1.0% | 0.14 | below go/no-go sample bar (300 signals / 100 issuers); got 397 / 79 |
| S7_unusual_selling | **PASS** | 2,793 | 980 | 18.2% | 1.01 | meets sample bar and research targets |
| S7N_naive_selling | **PASS** | 48,604 | 1,979 | 13.5% | 0.76 | meets sample bar and research targets |
| S8_combined_signal | **PASS** | 1,600 | 698 | 13.2% | 0.64 | meets sample bar and research targets |

## Recommendation

**Paper-trading candidates (PASS):** S4A_no_fundamental_filter, S7_unusual_selling, S7N_naive_selling, S8_combined_signal. Still exploratory / survivor-only; paper trade only, **no automatic live execution**.
S7* PASS readings use the same long cash simulator as purchases (sell-strategy uses / exploratory short reading) — interpret with care; do not treat them as a validated short book.
PROMISING (sample bar met; evidence incomplete or below IR/ann targets): S0_naive_buying, S1_meaningful_buying, S2_cluster_buying, S3_opportunistic_buying, S4B_positive_fcf, S4C_positive_fcf_and_revenue_growth, S5_high_conviction.
INCONCLUSIVE (below sample bar or thin evidence): S6_successful_insiders.

## S8 combined signal

Fitted on **development only** (n=3,778, R²=0.0509, ridge=1.0). Mean mkt_60 excess on all gated events: 1.3937%; on score≥0: 3.4823% (n=2,148).

Largest |weights| (z-scored features):

- `drawdown`: +0.0457
- `conflict_sales`: +0.0138
- `log_value`: -0.0065
- `prior_perf`: +0.0060
- `executive`: -0.0054
- `fcf_health`: -0.0052

S8 final-test verdict: **PASS** (1,600 signals / 698 issuers).
OOS portfolio total return: S8 59.2% vs S4A (best individual purchase PASS) 42.0% — S8 is above that baseline on the same simulator (exploratory / survivor-only).
Validation portfolio total return for S8: 61.7% (purchase strategies were mostly negative in M4 on this window).

## Validation contrast (2021–2022 counts only)

Validation portfolio returns were mostly negative for purchase strategies (see Milestone 4 exit). Counts here for sample-size context:

| Strategy | Val signals | Val issuers |
|---|---|---|
| S0_naive_buying | 4,277 | 1,001 |
| S1_meaningful_buying | 1,437 | 628 |
| S2_cluster_buying | 441 | 293 |
| S3_opportunistic_buying | 1,451 | 729 |
| S4A_no_fundamental_filter | 1,420 | 516 |
| S4B_positive_fcf | 702 | 294 |
| S4C_positive_fcf_and_revenue_growth | 550 | 235 |
| S5_high_conviction | 175 | 116 |
| S6_successful_insiders | 298 | 86 |
| S7_unusual_selling | 1,324 | 681 |
| S7N_naive_selling | 27,127 | 1,656 |
| S8_combined_signal | 786 | 390 |

## Spec §20 checklist (research thresholds)

- Positive final OOS net alpha (portfolio total return stand-in)
- ≥3% annualized excess target
- Information ratio > 0.5
- ≥300 signals and ≥100 issuers
- Parameter stability / FDR / factor adjustment: deferred where artefacts absent; absence blocks PASS rather than inventing evidence

Label: **exploratory / survivor-only** throughout.
