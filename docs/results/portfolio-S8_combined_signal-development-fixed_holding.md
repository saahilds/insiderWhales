# Portfolio backtest: S8_combined_signal / development / fixed_holding

> **Exploratory, survivor-only.** Free yfinance prices; delisted names are mostly absent. Cash earns 0% in the baseline. Not valid for profitability conclusions.

Window: 2015-01-01 to 2020-12-31. Exit rule: `fixed_holding`.

## Summary

- Initial capital: 100,000
- Final equity: 226,716.74
- Total return: 126.72%
- Buys / sells: 58 / 38
- Rejections: 2137
- Total transaction costs: 656.64

Rejected signals are in `rejections.parquet` with a reason code (`insufficient_cash`, `max_positions`, `max_position_weight`, `max_sector_weight`, `max_adv_participation`, `already_holding`, `missing_entry_price`, `duplicate_issuer_same_day`, `size_rounds_to_zero`).
