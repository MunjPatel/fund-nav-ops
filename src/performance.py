"""Performance measurement: TWR (net and gross), MWR/IRR, risk stats, monthly table, sleeve attribution."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from config import INITIAL_CAPITAL

RF_ANNUAL = 0.04
TRADING_DAYS = 252


def daily_returns(nav: pd.DataFrame, flows: pd.DataFrame) -> pd.DataFrame:
    net = nav["nav_per_share"].pct_change().fillna(0.0)
    flow = flows.set_index("date")["amount"].reindex(nav.index, fill_value=0.0)
    gav_prev = nav["gav"].shift(1)
    # GAV excludes fee accruals, so adding back fees paid gives a pre-fee (gross) return.
    gross = ((nav["gav"] + nav["fees_paid"] - flow) / gav_prev - 1.0).fillna(0.0)
    return pd.DataFrame({"net": net, "gross": gross})


def risk_stats(r: pd.Series) -> dict:
    r = r.iloc[1:]
    wealth = (1 + r).cumprod()
    years = len(r) / TRADING_DAYS
    total = wealth.iloc[-1] - 1
    cagr = wealth.iloc[-1] ** (1 / years) - 1
    vol = r.std(ddof=1) * np.sqrt(TRADING_DAYS)
    excess = r - RF_ANNUAL / TRADING_DAYS
    sharpe = excess.mean() / r.std(ddof=1) * np.sqrt(TRADING_DAYS)
    downside = r[r < 0].std(ddof=1) * np.sqrt(TRADING_DAYS)
    dd = wealth / wealth.cummax() - 1
    mdd = dd.min()
    return dict(
        total_return=total, cagr=cagr, ann_vol=vol, sharpe=sharpe,
        sortino=(cagr - RF_ANNUAL) / downside if downside > 0 else np.nan,
        max_drawdown=mdd, calmar=cagr / abs(mdd) if mdd < 0 else np.nan,
        hit_rate=(r > 0).mean(), best_day=r.max(), worst_day=r.min(),
    )


def monthly_table(r: pd.Series) -> pd.DataFrame:
    m = (1 + r).groupby([r.index.year, r.index.month]).prod() - 1
    tbl = m.unstack()
    tbl.columns = [pd.Timestamp(2000, c, 1).strftime("%b") for c in tbl.columns]
    tbl["YTD"] = (1 + m).groupby(level=0).prod() - 1
    tbl.index.name = "Year"
    return tbl


def period_returns(r: pd.Series) -> dict:
    last = r.index[-1]
    mtd = (1 + r[(r.index.year == last.year) & (r.index.month == last.month)]).prod() - 1
    ytd = (1 + r[r.index.year == last.year]).prod() - 1
    return dict(as_of=str(last.date()), daily=r.iloc[-1], mtd=mtd, ytd=ytd, itd=(1 + r).prod() - 1)


def xirr(cashflows: list[tuple[pd.Timestamp, float]]) -> float:
    t0 = cashflows[0][0]

    def npv(rate):
        return sum(cf / (1 + rate) ** ((d - t0).days / 365.0) for d, cf in cashflows)

    return brentq(npv, -0.99, 5.0)


def money_weighted_return(nav: pd.DataFrame, flows: pd.DataFrame) -> float:
    cfs = [(nav.index[0], -INITIAL_CAPITAL)]
    cfs += [(r.date, -r.amount) for r in flows.itertuples()]
    cfs.append((nav.index[-1], float(nav["nav"].iloc[-1])))
    return xirr(cfs)


def sleeve_attribution(sleeve_pnl: pd.DataFrame, nav: pd.DataFrame) -> pd.DataFrame:
    nav_prev = nav["nav"].shift(1).bfill()
    contrib = sleeve_pnl.div(nav_prev, axis=0)
    monthly = (contrib.groupby([contrib.index.year, contrib.index.month]).sum())
    monthly.index = [f"{y}-{m:02d}" for y, m in monthly.index]
    return monthly
