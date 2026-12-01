# Portfolio backtest: S7N_naive_selling / validation / fixed_holding

> **Exploratory, survivor-only.** Free yfinance prices; delisted names are mostly absent. Cash earns 0% in the baseline. Not valid for profitability conclusions.

Window: 2021-01-01 to 2022-12-31. Exit rule: `fixed_holding`.

## Summary

- Initial capital: 100,000
- Final equity: 114,651.73
- Total return: 14.65%
- Buys / sells: 53 / 37
- Rejections: 23637
- Total transaction costs: 650.12

Rejected signals are in `rejections.parquet` with a reason code (`insufficient_cash`, `max_positions`, `max_position_weight`, `max_sector_weight`, `max_adv_participation`, `already_holding`, `missing_entry_price`, `duplicate_issuer_same_day`, `size_rounds_to_zero`).
