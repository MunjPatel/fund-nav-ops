"""Synthetic but realistic daily equity prices and dividend events."""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import DIVIDEND_TICKERS, N_DAYS, SLEEVES, START_DATE


def all_tickers() -> list[str]:
    return [t for names in SLEEVES.values() for t in names]


def simulate_prices(seed: int) -> pd.DataFrame:
    """One-factor market model with sleeve-level factors; returns close prices (dates x tickers)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(START_DATE, periods=N_DAYS)
    tickers = all_tickers()
    market = rng.normal(0.0003, 0.010, N_DAYS)
    sleeve_factor = {s: rng.normal(0.0, 0.006, N_DAYS) for s in SLEEVES}
    rets = {}
    for sleeve, names in SLEEVES.items():
        for t in names:
            beta = rng.uniform(0.7, 1.3)
            # Slow-moving drift regime per name gives trend-followers something real to find.
            drift = np.repeat(rng.normal(0.0, 0.0012, N_DAYS // 63 + 1), 63)[:N_DAYS]
            idio = drift + rng.normal(0.0001, 0.014, N_DAYS)
            rets[t] = beta * market + sleeve_factor[sleeve] + idio
    r = pd.DataFrame(rets, index=dates)[tickers]
    start = pd.Series(rng.uniform(40, 400, len(tickers)), index=tickers)
    prices = start * np.exp(r.cumsum())
    return prices.round(2)


def dividend_events(prices: pd.DataFrame) -> pd.DataFrame:
    """Quarterly ex-dividend events (per-share cash) on the first business day of Feb/May/Aug/Nov."""
    rows = []
    for t, yld in DIVIDEND_TICKERS.items():
        for d in prices.index:
            if d.month in (2, 5, 8, 11) and d.day <= 3 and (not rows or rows[-1][:2] != (t, d.to_period("M"))):
                if any(r[0] == t and r[1] == d.to_period("M") for r in rows):
                    continue
                rows.append((t, d.to_period("M"), d, round(float(prices.at[d, t]) * yld, 4)))
    df = pd.DataFrame(rows, columns=["ticker", "period", "ex_date", "dps"]).drop(columns="period")
    return df.sort_values("ex_date").reset_index(drop=True)
