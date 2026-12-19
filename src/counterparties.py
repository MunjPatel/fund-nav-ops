"""Prime broker and fund administrator views of the book, with injected, logged breaks.

Every injected discrepancy is written to a manifest so the reconciliation and NAV
verification layers can be scored on precision / recall rather than eyeballed.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import INITIAL_CAPITAL, MGMT_FEE_RATE
from fund import FundResult


@dataclass
class CounterpartyViews:
    pb_trades: pd.DataFrame
    admin_trades: pd.DataFrame
    pb_positions: pd.DataFrame  # dates x tickers quantity
    pb_cash: pd.Series
    admin_nav: pd.DataFrame
    manifest: pd.DataFrame


def signed_qty(trades: pd.DataFrame) -> pd.Series:
    return np.where(trades["side"] == "BUY", 1, -1) * trades["quantity"]


def position_matrix(trades: pd.DataFrame, dates: pd.DatetimeIndex, tickers: list[str]) -> pd.DataFrame:
    t = trades.assign(sq=signed_qty(trades))
    piv = t.pivot_table(index="trade_date", columns="ticker", values="sq", aggfunc="sum")
    return piv.reindex(index=dates, columns=tickers).fillna(0).cumsum().astype("int64")


def cash_balance(trades: pd.DataFrame, ledger: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.Series:
    trade_cash = -(signed_qty(trades) * trades["price"] + trades["commission"])
    by_day = pd.Series(trade_cash.values, index=trades["trade_date"]).groupby(level=0).sum()
    other = ledger[ledger["type"] != "TRADE"].groupby("date")["amount"].sum()
    flows = by_day.reindex(dates, fill_value=0.0) + other.reindex(dates, fill_value=0.0)
    return INITIAL_CAPITAL + flows.cumsum()


def build_views(book: FundResult, prices: pd.DataFrame, dividends: pd.DataFrame, seed: int) -> CounterpartyViews:
    rng = np.random.default_rng(seed + 101)
    dates = prices.index
    tickers = list(prices.columns)
    trades = book.trades
    manifest: list[dict] = []

    # ── Prime broker trade file ────────────────────────────────────────────────
    pb = trades.copy()
    ids = rng.choice(trades["trade_id"].values, size=24, replace=False)
    missing, qty_bad, px_bad, dup = ids[:6], ids[6:12], ids[12:18], ids[18:24]
    for tid in missing:
        manifest.append(dict(layer="trade", break_type="missing_at_pb", key=tid, counterparty="PB"))
    pb = pb[~pb["trade_id"].isin(missing)].copy()
    for tid in qty_bad:
        pb.loc[pb["trade_id"] == tid, "quantity"] += 100
        manifest.append(dict(layer="trade", break_type="quantity_mismatch", key=tid, counterparty="PB"))
    for tid in px_bad:
        pb.loc[pb["trade_id"] == tid, "price"] = (pb.loc[pb["trade_id"] == tid, "price"] * 1.0015).round(4)
        manifest.append(dict(layer="trade", break_type="price_mismatch", key=tid, counterparty="PB"))
    pb = pd.concat([pb, trades[trades["trade_id"].isin(dup)]], ignore_index=True)
    for tid in dup:
        manifest.append(dict(layer="trade", break_type="duplicate_at_pb", key=tid, counterparty="PB"))
    pb = pb.sort_values(["trade_date", "trade_id"]).reset_index(drop=True)

    # ── Administrator trade file (commission booking errors) ───────────────────
    admin = trades.copy()
    comm_bad = rng.choice(np.setdiff1d(trades["trade_id"].values, ids), size=6, replace=False)
    for tid in comm_bad:
        admin.loc[admin["trade_id"] == tid, "commission"] += 25.0
        manifest.append(dict(layer="trade", break_type="commission_mismatch", key=tid, counterparty="ADMIN"))

    pb_pos = position_matrix(pb, dates, tickers)
    pb_cash = cash_balance(pb, book.cash_ledger, dates)

    # ── Administrator NAV with injected valuation / accrual errors ─────────────
    nav = book.nav
    admin_nav = nav[["market_value", "cash", "mgmt_fee_accrued", "opex_accrued", "perf_fee_accrued"]].copy()
    int_pos = position_matrix(trades, dates, tickers)
    month_ends = set(nav.index[nav["fees_paid"] > 0])

    candidates = [d for d in dates[80:-5] if d not in month_ends]
    for d in rng.choice(candidates, size=3, replace=False):
        d = pd.Timestamp(d)
        held = int_pos.loc[d]
        t = held[held != 0].abs().idxmax()
        i = dates.get_loc(d)
        delta = float(held[t] * (prices.iloc[i - 1][t] - prices.iloc[i][t]))
        admin_nav.loc[d, "market_value"] += delta
        manifest.append(dict(layer="nav", break_type="stale_price", key=str(d.date()), counterparty="ADMIN",
                             detail=f"{t} priced at prior close"))

    months = sorted({d.to_period("M") for d in dates[60:-25]})
    fee_month, opex_month = rng.choice(len(months), size=2, replace=False)
    fm, om = months[fee_month], months[opex_month]
    in_fm = admin_nav.index.to_period("M") == fm
    admin_nav.loc[in_fm, "mgmt_fee_accrued"] *= 0.0175 / MGMT_FEE_RATE
    for d in admin_nav.index[in_fm & (admin_nav["mgmt_fee_accrued"] > 0)]:
        manifest.append(dict(layer="nav", break_type="mgmt_fee_rate", key=str(d.date()), counterparty="ADMIN",
                             detail="175 bps applied vs 150 bps LPA"))
    in_om = admin_nav.index.to_period("M") == om
    for d in admin_nav.index[in_om & (admin_nav["opex_accrued"] > 0)]:
        manifest.append(dict(layer="nav", break_type="opex_not_accrued", key=str(d.date()), counterparty="ADMIN",
                             detail="operating expense accrual omitted"))
    admin_nav.loc[in_om, "opex_accrued"] = 0.0

    div_cash = book.cash_ledger[book.cash_ledger["type"] == "DIVIDEND"]
    div_cash = div_cash[div_cash["amount"].abs() > 1000]
    if len(div_cash):
        ev = div_cash.iloc[len(div_cash) // 2]
        start = dates.get_loc(ev.date)
        window = dates[start : start + 10]
        admin_nav.loc[window, "cash"] -= ev.amount
        for d in window:
            manifest.append(dict(layer="nav", break_type="dividend_not_booked", key=str(d.date()),
                                 counterparty="ADMIN", detail=f"{ev.ticker} dividend {ev.amount:,.0f}"))

    admin_nav["nav"] = (admin_nav["market_value"] + admin_nav["cash"] - admin_nav["mgmt_fee_accrued"]
                        - admin_nav["opex_accrued"] - admin_nav["perf_fee_accrued"])
    admin_nav["nav_per_share"] = admin_nav["nav"] / nav["units"]

    return CounterpartyViews(pb, admin, pb_pos, pb_cash, admin_nav, pd.DataFrame(manifest))
