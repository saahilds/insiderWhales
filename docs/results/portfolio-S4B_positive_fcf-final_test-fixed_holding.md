# Portfolio backtest: S4B_positive_fcf / final_test / fixed_holding

> **Exploratory, survivor-only.** Free yfinance prices; delisted names are mostly absent. Cash earns 0% in the baseline. Not valid for profitability conclusions.

Window: 2023-01-01 to 2026-09-30. Exit rule: `fixed_holding`.

## Summary

- Initial capital: 100,000
- Final equity: 102,718.69
- Total return: 2.72%
- Buys / sells: 42 / 31
- Rejections: 1346
- Total transaction costs: 454.08

Rejected signals are in `rejections.parquet` with a reason code (`insufficient_cash`, `max_positions`, `max_position_weight`, `max_sector_weight`, `max_adv_participation`, `already_holding`, `missing_entry_price`, `duplicate_issuer_same_day`, `size_rounds_to_zero`).
