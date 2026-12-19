"""End-to-end run: book -> counterparty files -> reconciliation -> NAV verification -> performance -> Excel pack."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from config import OUTPUTS, SEED
from counterparties import build_views, cash_balance, position_matrix
from fund import run_fund
from market import dividend_events, simulate_prices
from performance import (daily_returns, money_weighted_return, monthly_table, period_returns, risk_stats,
                         sleeve_attribution)
from recon import (detection_metrics, explain_cash_events, nav_detection_metrics, reconcile_cash,
                   reconcile_positions, reconcile_trades, verify_nav)
from report import write_pack


def main() -> None:
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    prices = simulate_prices(SEED)
    divs = dividend_events(prices)
    book = run_fund(prices, divs)
    views = build_views(book, prices, divs, SEED)

    trade_breaks = reconcile_trades(book.trades, views.pb_trades, views.admin_trades)
    internal_pos = position_matrix(book.trades, prices.index, list(prices.columns))
    pos_breaks = reconcile_positions(internal_pos, views.pb_positions, trade_breaks)
    internal_cash = cash_balance(book.trades, book.cash_ledger, prices.index)
    cash = reconcile_cash(internal_cash, views.pb_cash)
    cash_events = explain_cash_events(cash, trade_breaks)
    nav_check = verify_nav(book.nav, views.admin_nav)

    trade_m = detection_metrics(trade_breaks, views.manifest, "trade", "trade_id")
    nav_m = nav_detection_metrics(nav_check, views.manifest)

    rets = daily_returns(book.nav, book.flows)
    net_stats, gross_stats = risk_stats(rets["net"]), risk_stats(rets["gross"])
    mwr = money_weighted_return(book.nav, book.flows)
    monthly = monthly_table(rets["net"].iloc[1:])
    periods = period_returns(rets["net"])
    sleeves = sleeve_attribution(book.sleeve_pnl, book.nav)

    stats = pd.DataFrame([
        dict(metric=k, net=net_stats[k], gross=gross_stats[k]) for k in net_stats
    ])
    total_fees = float(book.nav["fees_paid"].sum())
    summary = pd.DataFrame([
        ("Trades booked", len(book.trades)),
        ("Trade breaks flagged", len(trade_breaks)),
        ("Trade-break precision", trade_m["precision"]),
        ("Trade-break recall", trade_m["recall"]),
        ("Position break episodes", len(pos_breaks)),
        ("Cash break events", len(cash_events)),
        ("Cash events explained by a trade break", int((cash_events["root_cause"] != "unexplained").sum())),
        ("NAV days outside 0.5bp tolerance", int(nav_check["flag"].sum())),
        ("NAV recall: tolerance check only", nav_m["tolerance_only"]["recall"]),
        ("NAV recall: + component recompute", nav_m["with_component_check"]["recall"]),
        ("NAV-check precision", nav_m["precision"]),
        ("NAV driver attribution accuracy", nav_m["driver_attribution_accuracy"]),
        ("Ending NAV ($)", round(float(book.nav["nav"].iloc[-1]), 2)),
        ("Ending NAV/share", round(float(book.nav["nav_per_share"].iloc[-1]), 4)),
        ("Net TWR (ITD)", round(net_stats["total_return"], 4)),
        ("Gross TWR (ITD)", round(gross_stats["total_return"], 4)),
        ("Money-weighted return (IRR, ann.)", round(mwr, 4)),
        ("Net Sharpe", round(net_stats["sharpe"], 3)),
        ("Max drawdown (net)", round(net_stats["max_drawdown"], 4)),
        ("Total fees paid ($)", round(total_fees, 2)),
    ], columns=["item", "value"])

    write_pack(OUTPUTS / "fund_ops_pack.xlsx", summary=summary, trade_breaks=trade_breaks, position_breaks=pos_breaks,
               cash=cash, nav_check=nav_check, nav=book.nav, monthly=monthly, stats=stats, sleeves=sleeves)

    # Committed artifacts for the dashboard
    book.nav.to_csv(OUTPUTS / "nav_daily.csv")
    rets.to_csv(OUTPUTS / "daily_returns.csv")
    trade_breaks.to_csv(OUTPUTS / "trade_breaks.csv", index=False)
    pos_breaks.to_csv(OUTPUTS / "position_breaks.csv", index=False)
    cash.to_csv(OUTPUTS / "cash_recon.csv")
    cash_events.to_csv(OUTPUTS / "cash_events.csv", index=False)
    nav_check.to_csv(OUTPUTS / "nav_verification.csv")
    views.manifest.to_csv(OUTPUTS / "break_manifest.csv", index=False)
    monthly.to_csv(OUTPUTS / "monthly_returns.csv")
    stats.to_csv(OUTPUTS / "risk_stats.csv", index=False)
    sleeves.to_csv(OUTPUTS / "sleeve_attribution.csv")
    summary.to_csv(OUTPUTS / "summary.csv", index=False)

    meta = dict(trade_detection=trade_m, nav_detection=nav_m, periods=periods, mwr=mwr,
                net=net_stats, gross=gross_stats, total_fees=total_fees)
    (OUTPUTS / "meta.json").write_text(json.dumps(meta, indent=2, default=float), encoding="utf-8")

    fig, ax = plt.subplots(2, 1, figsize=(12, 6.75), gridspec_kw=dict(height_ratios=[2, 1]), sharex=True)
    fig.patch.set_facecolor("#0f1419")
    for a in ax:
        a.set_facecolor("#1a2332")
        a.tick_params(colors="#e7ecf3")
        for s in a.spines.values():
            s.set_color("#243044")
    ax[0].plot((1 + rets["gross"]).cumprod(), color="#38bdf8", label="Gross (pre-fee)")
    ax[0].plot(book.nav["nav_per_share"] / 100, color="#2dd4bf", label="Net NAV/share")
    ax[0].set_title("Fund NAV & Performance Ops: gross vs net growth, admin NAV breaks", color="#e7ecf3")
    ax[0].legend(facecolor="#1a2332", labelcolor="#e7ecf3")
    ax[1].bar(nav_check.index, nav_check["diff_bps"], color=["#f87171" if f else "#8b9bb4" for f in nav_check["flag"]])
    ax[1].axhline(0.5, color="#f59e0b", ls="--", lw=0.8)
    ax[1].axhline(-0.5, color="#f59e0b", ls="--", lw=0.8)
    ax[1].set_ylabel("Admin - internal (bps)", color="#e7ecf3")
    fig.tight_layout()
    fig.savefig(OUTPUTS / "nav_overview.png", dpi=100, facecolor=fig.get_facecolor())

    memo = f"""# Research memo: Fund NAV & Performance Ops

**Question.** Can a small fund-ops stack catch every trade, position, cash, and NAV discrepancy between the
internal book, the prime broker, and the administrator before a NAV is struck, and explain *why* each one happened?

## Results (seed {SEED}, {len(prices)} business days, {len(book.trades):,} trades)

- **Trade reconciliation:** {trade_m['flagged']} breaks flagged vs {trade_m['injected']} injected
  (precision {trade_m['precision']:.0%}, recall {trade_m['recall']:.0%}) across missing, duplicate,
  quantity, price, and commission breaks.
- **Positions:** {len(pos_breaks)} break episodes, each traced to its originating trade break.
- **Cash:** {len(cash_events)} prime-broker cash break events, {int((cash_events['root_cause'] != 'unexplained').sum())}
  of them traced to a specific trade break.
- **NAV verification:** a 0.5 bp NAV/share tolerance alone caught {nav_m['tolerance_only']['recall']:.0%} of injected
  admin error days; adding a component-level recompute (market value, cash, management fee, expenses, performance fee)
  raised recall to {nav_m['with_component_check']['recall']:.0%} at {nav_m['precision']:.0%} precision. The primary
  driver was identified correctly on {nav_m['driver_attribution_accuracy']:.0%} of single-cause days.
- **Performance:** net TWR {net_stats['total_return']:.2%} vs gross {gross_stats['total_return']:.2%};
  money-weighted IRR {mwr:.2%} p.a. (differs from TWR because of the mid-period subscription and redemption);
  net Sharpe {net_stats['sharpe']:.2f}; max drawdown {net_stats['max_drawdown']:.2%};
  fees paid ${total_fees:,.0f}.

## Limitations

Prices are simulated with a one-factor model; strategies are simple sleeves meant to generate realistic trade
flow rather than alpha. Admin errors are injected with known ground truth so the controls can be scored.
"""
    (OUTPUTS / "RESEARCH_MEMO.md").write_text(memo, encoding="utf-8")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
