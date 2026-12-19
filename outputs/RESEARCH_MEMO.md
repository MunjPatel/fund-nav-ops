# Research memo: Fund NAV & Performance Ops

**Question.** Can a small fund-ops stack catch every trade, position, cash, and NAV discrepancy between the
internal book, the prime broker, and the administrator before a NAV is struck, and explain *why* each one happened?

## Results (seed 7, 504 business days, 1,226 trades)

- **Trade reconciliation:** 30 breaks flagged vs 30 injected
  (precision 100%, recall 100%) across missing, duplicate,
  quantity, price, and commission breaks.
- **Positions:** 11 break episodes, each traced to its originating trade break.
- **Cash:** 23 prime-broker cash break events, 23
  of them traced to a specific trade break.
- **NAV verification:** a 0.5 bp NAV/share tolerance alone caught 78% of injected
  admin error days; adding a component-level recompute (market value, cash, management fee, expenses, performance fee)
  raised recall to 100% at 100% precision. The primary
  driver was identified correctly on 100% of single-cause days.
- **Performance:** net TWR 2.80% vs gross 6.97%;
  money-weighted IRR 1.65% p.a. (differs from TWR because of the mid-period subscription and redemption);
  net Sharpe -0.45; max drawdown -9.55%;
  fees paid $2,084,260.

## Limitations

Prices are simulated with a one-factor model; strategies are simple sleeves meant to generate realistic trade
flow rather than alpha. Admin errors are injected with known ground truth so the controls can be scored.
