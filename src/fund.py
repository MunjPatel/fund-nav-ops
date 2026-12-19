"""Daily fund engine: systematic sleeves -> trades, positions, cash ledger, NAV with fee accruals.

This is the *internal book of record*. Prime broker and administrator views are derived
from it (with injected breaks) in `counterparties.py`.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import (
    CAPITAL_FLOWS,
    COMMISSION_BPS,
    INITIAL_CAPITAL,
    INITIAL_NAV_PER_SHARE,
    MGMT_FEE_RATE,
    OPEX_RATE,
    PERF_FEE_RATE,
    REBALANCE_EVERY,
    SLEEVES,
    SLIPPAGE_BPS,
)

LOOKBACK = 60


@dataclass
class FundResult:
    trades: pd.DataFrame
    positions: pd.DataFrame
    cash_ledger: pd.DataFrame
    nav: pd.DataFrame
    sleeve_pnl: pd.DataFrame
    flows: pd.DataFrame


def _sleeve_weights(sleeve: str, hist: pd.DataFrame) -> pd.Series:
    """Dollar-neutral, gross 1.0 long/short weights inside one sleeve (2 long, 2 short)."""
    names = SLEEVES[sleeve]
    px = hist[names]
    if sleeve == "Momentum":
        score = px.iloc[-1] / px.iloc[-40] - 1.0
    elif sleeve == "MeanReversion":
        score = -(px.iloc[-1] / px.iloc[-6] - 1.0)
    else:  # StatArb: relative strength of each name vs its peer group, vol-scaled
        lp = np.log(px.iloc[-LOOKBACK:])
        spread = lp.sub(lp.mean(axis=1), axis=0)
        vol = lp.diff().std(ddof=0).replace(0, np.nan)
        score = ((spread.iloc[-1] - spread.iloc[0]) / vol).fillna(0.0)
    ranked = score.sort_values()
    w = pd.Series(0.0, index=names)
    w[ranked.index[-2:]] = 0.25
    w[ranked.index[:2]] = -0.25
    return w


def run_fund(prices: pd.DataFrame, dividends: pd.DataFrame) -> FundResult:
    dates = prices.index
    tickers = list(prices.columns)
    sleeve_of = {t: s for s, names in SLEEVES.items() for t in names}
    flows_by_idx = dict(CAPITAL_FLOWS)
    divs_by_date = {d: g for d, g in dividends.groupby("ex_date")}

    qty = pd.Series(0, index=tickers, dtype="int64")
    cash = INITIAL_CAPITAL
    units = INITIAL_CAPITAL / INITIAL_NAV_PER_SHARE
    hwm = INITIAL_NAV_PER_SHARE
    mgmt_accr = opex_accr = 0.0
    navps_prev = INITIAL_NAV_PER_SHARE
    nav_prev = INITIAL_CAPITAL

    trades, positions, ledger, nav_rows, pnl_rows, flow_rows = [], [], [], [], [], []
    trade_seq = 0

    for i, d in enumerate(dates):
        p = prices.loc[d]
        sleeve_pnl = {s: 0.0 for s in SLEEVES}
        if i > 0:
            dp = p - prices.iloc[i - 1]
            for t in tickers:
                sleeve_pnl[sleeve_of[t]] += float(qty[t] * dp[t])

        # Dividends on ex-date (long receives, short pays)
        if d in divs_by_date:
            for _, ev in divs_by_date[d].iterrows():
                amt = float(qty[ev.ticker] * ev.dps)
                if amt != 0.0:
                    cash += amt
                    sleeve_pnl[sleeve_of[ev.ticker]] += amt
                    ledger.append((d, "DIVIDEND", ev.ticker, round(amt, 2)))

        # Capital activity at prior NAV/share
        if i in flows_by_idx:
            amt = flows_by_idx[i]
            cash += amt
            du = amt / navps_prev
            units += du
            ledger.append((d, "SUBSCRIPTION" if amt > 0 else "REDEMPTION", "", round(amt, 2)))
            flow_rows.append((d, amt, navps_prev, du))

        # Rebalance
        if i >= LOOKBACK and i % REBALANCE_EVERY == 0:
            hist = prices.iloc[: i + 1]
            sleeve_cap = nav_prev / len(SLEEVES)
            for sleeve in SLEEVES:
                w = _sleeve_weights(sleeve, hist)
                for t, wt in w.items():
                    target = int(round(wt * sleeve_cap / p[t]))
                    dq = target - int(qty[t])
                    if dq == 0:
                        continue
                    side = 1 if dq > 0 else -1
                    px = round(float(p[t]) * (1 + side * SLIPPAGE_BPS / 1e4), 4)
                    notional = dq * px
                    comm = round(abs(notional) * COMMISSION_BPS / 1e4, 2)
                    cash -= notional + comm
                    qty[t] += dq
                    sleeve_pnl[sleeve] += dq * (float(p[t]) - px) - comm
                    trade_seq += 1
                    trades.append(
                        (f"T{trade_seq:06d}", d, t, sleeve, "BUY" if dq > 0 else "SELL", abs(dq), px,
                         round(abs(notional), 2), comm)
                    )
                    ledger.append((d, "TRADE", t, round(-(notional + comm), 2)))

        mv = float((qty * p).sum())
        gav = cash + mv
        days = (d - dates[i - 1]).days if i > 0 else 0
        mgmt_today = gav * MGMT_FEE_RATE * days / 365.0
        opex_today = gav * OPEX_RATE * days / 365.0
        mgmt_accr += mgmt_today
        opex_accr += opex_today
        pre_perf = gav - mgmt_accr - opex_accr
        navps_pre = pre_perf / units
        perf_accr = max(0.0, navps_pre - hwm) * units * PERF_FEE_RATE
        nav = pre_perf - perf_accr
        navps = nav / units

        row = dict(
            date=d, market_value=mv, cash=cash, gav=gav, mgmt_fee_accrued=mgmt_accr,
            opex_accrued=opex_accr, perf_fee_accrued=perf_accr, nav=nav, units=units,
            nav_per_share=navps, hwm=hwm, mgmt_fee_today=mgmt_today, opex_today=opex_today,
            fees_paid=0.0,
        )

        month_end = i == len(dates) - 1 or dates[i + 1].month != d.month
        if month_end:
            paid = mgmt_accr + opex_accr + perf_accr
            cash -= paid
            ledger.append((d, "FEES_PAID", "", round(-paid, 2)))
            if perf_accr > 0:
                hwm = navps
            mgmt_accr = opex_accr = 0.0
            row.update(cash=cash, gav=cash + mv, mgmt_fee_accrued=0.0, opex_accrued=0.0,
                       perf_fee_accrued=0.0, fees_paid=paid, hwm=hwm)
        nav_rows.append(row)

        for t in tickers:
            if qty[t] != 0:
                positions.append((d, t, sleeve_of[t], int(qty[t]), float(p[t]), float(qty[t] * p[t])))
        pnl_rows.append(dict(date=d, **sleeve_pnl))
        navps_prev, nav_prev = navps, nav

    return FundResult(
        trades=pd.DataFrame(trades, columns=["trade_id", "trade_date", "ticker", "sleeve", "side", "quantity",
                                             "price", "notional", "commission"]),
        positions=pd.DataFrame(positions, columns=["date", "ticker", "sleeve", "quantity", "price", "market_value"]),
        cash_ledger=pd.DataFrame(ledger, columns=["date", "type", "ticker", "amount"]),
        nav=pd.DataFrame(nav_rows).set_index("date"),
        sleeve_pnl=pd.DataFrame(pnl_rows).set_index("date"),
        flows=pd.DataFrame(flow_rows, columns=["date", "amount", "nav_per_share", "units"]),
    )
