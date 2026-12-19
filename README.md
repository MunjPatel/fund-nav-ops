# Fund NAV & Performance Ops

Daily hedge-fund operations stack: **three-way reconciliation** (internal book vs prime broker vs administrator),
**NAV verification** with fee/expense accruals, and **performance reporting** (TWR, IRR, risk stats, sleeve
attribution), exported to an Excel management pack.

Every discrepancy is injected with known ground truth, so each control is scored on precision and recall instead of eyeballed.

## What it does

| Layer | Detail |
|---|---|
| Book of record | 3 systematic sleeves (momentum, short-term reversal, relative strength) on 15 US equities; 1,200+ trades over 2 years; dividends, a subscription and a redemption |
| NAV | GAV = positions + cash; management fee (1.5%) and opex (0.20%) accrued daily act/365; 20% performance fee over a high-water mark, crystallized month-end |
| Trade recon | Missing, duplicate, quantity, price (PB) and commission (admin) breaks |
| Position / cash recon | Break episodes and cash events traced back to the trade break that caused them |
| NAV verification | Admin vs internal NAV/share at 0.5 bp tolerance **plus** a component-level recompute (market value, cash, mgmt fee, opex, perf fee) with primary-driver attribution |
| Performance | Daily/MTD/YTD/ITD, gross vs net TWR, money-weighted IRR, Sharpe/Sortino/max drawdown/Calmar, monthly table, sleeve contribution |
| Reporting | `outputs/fund_ops_pack.xlsx` with formatted sheets and live Excel formulas on the NAV tolerance check |

## Results (seed 7)

- Trade breaks: **30 / 30 caught, 100% precision**; 24 / 24 cash events explained by a specific trade break.
- NAV checks: the 0.5 bp tolerance alone caught **78%** of admin error days. Small early-month fee and expense errors stay below the threshold until they accumulate. The component recompute raised recall to **100% at 100% precision**, and the primary driver was correct on every single-cause day.
- Performance: gross TWR 7.0% vs net 2.8% over two years (fees $2.1M including crystallized performance fees). The money-weighted IRR differs from TWR because of mid-period capital flows.

See [`outputs/RESEARCH_MEMO.md`](outputs/RESEARCH_MEMO.md).

## Quick start

```bash
pip install -r requirements.txt
python scripts/run_mvp.py
streamlit run app/dashboard.py
pytest tests -q
```

## Limitations

Prices come from a one-factor simulation and the sleeves exist to generate realistic trade flow and P&L, not to claim alpha. Admin errors are synthetic, but they are the common real-world types: stale prices, wrong fee rates, missed accruals, and unbooked dividends.
