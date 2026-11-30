# Robustness: S0_test / development

> **Exploratory, survivor-only.** Free prices; Ken French factors when cached. Not valid for profitability conclusions.

## Portfolio metrics

| label | n | total_return | ann_return | ann_vol | sharpe | sortino | max_drawdown | calmar | win_rate | mean | information_ratio | excess_total |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| exposure_matched_SPY | 39 | 1.154e+07 | 4.283e+45 | 4.171 | 33.97 | nan | 0 | nan | 1 | 0.5622 | None | None |
| S0_test | 39 | -0.02929 | -0.1747 | 0.1308 | -1.573 | -1.539 | -0.05882 | -2.971 | 0.4615 | -0.0008162 | -5097 | -1 |
| equal_weight_universe | 40 | -0.03348 | -0.1931 | 0.09722 | -2.463 | -2.493 | -0.03763 | -5.132 | 0.45 | -0.0009503 | None | None |

## Factor regression (FF5 + Mom)

| label | n | alpha_daily | alpha_ann | alpha_se | alpha_t | r_squared | beta_Mkt-RF | se_Mkt-RF | beta_SMB | se_SMB | beta_HML | se_HML | beta_RMW | se_RMW | beta_CMA | se_CMA | beta_Mom | se_Mom |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S0_test | 39 | -0.0004247 | -0.107 | 0.000209 | -2.032 | 0.9694 | 0.7802 | 0.01327 | 0.004858 | 0.02767 | 0.009427 | 0.0571 | 0.1701 | 0.04066 | 0.05469 | 0.05393 | -0.04616 | 0.03674 |

## Placebos

| placebo | n | mean | se | t |
|---|---|---|---|---|
| actual | 24 | 0.005 | 0.001398 | 3.578 |
| permuted_returns | 24 | 0.005 | 0.003125 | 1.6 |
| vs_random_sector_controls | 24 | 0 | 0 | nan |
| plan_scheduled | 8 | 0.005 | 0.002965 | 1.687 |
| plan_discretionary | 8 | 0.005 | 0.002965 | 1.687 |
| plan_unknown | 8 | 0.005 | 0.002965 | 1.687 |
| plan_not_known_scheduled | 16 | 0.005 | 0.001482 | 3.373 |

Placebo notes: `permuted_returns` scrambles outcomes across events (null of no cross-sectional structure); `vs_random_sector_controls` subtracts random same-sector means; `plan_*` buckets are by Form 4 plan status (discretionary-only is thin before April 2023). `random_entry_dates.parquet` holds scrambled entry dates for recomputing forward returns on a machine with prices.
