# Portfolio backtest: S4A_no_fundamental_filter / validation / fixed_holding

> **Exploratory, survivor-only.** Free yfinance prices; delisted names are mostly absent. Cash earns 0% in the baseline. Not valid for profitability conclusions.

Window: 2021-01-01 to 2022-12-31. Exit rule: `fixed_holding`.

## Summary

- Initial capital: 100,000
- Final equity: 79,527.31
- Total return: -20.47%
- Buys / sells: 38 / 32
- Rejections: 906
- Total transaction costs: 388.69

Rejected signals are in `rejections.parquet` with a reason code (`insufficient_cash`, `max_positions`, `max_position_weight`, `max_sector_weight`, `max_adv_participation`, `already_holding`, `missing_entry_price`, `duplicate_issuer_same_day`, `size_rounds_to_zero`).
