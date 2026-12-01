# Portfolio backtest: S1_meaningful_buying / final_test / fixed_holding

> **Exploratory, survivor-only.** Free yfinance prices; delisted names are mostly absent. Cash earns 0% in the baseline. Not valid for profitability conclusions.

Window: 2023-01-01 to 2026-09-30. Exit rule: `fixed_holding`.

## Summary

- Initial capital: 100,000
- Final equity: 112,600.73
- Total return: 12.60%
- Buys / sells: 47 / 29
- Rejections: 2522
- Total transaction costs: 497.70

Rejected signals are in `rejections.parquet` with a reason code (`insufficient_cash`, `max_positions`, `max_position_weight`, `max_sector_weight`, `max_adv_participation`, `already_holding`, `missing_entry_price`, `duplicate_issuer_same_day`, `size_rounds_to_zero`).
