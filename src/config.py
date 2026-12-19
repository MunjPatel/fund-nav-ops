"""Configuration for the fund NAV and performance operations engine."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"

SEED = 7
START_DATE = "2025-01-02"
N_DAYS = 504  # two years of business days

INITIAL_CAPITAL = 50_000_000.0
INITIAL_NAV_PER_SHARE = 100.0

MGMT_FEE_RATE = 0.015  # annual, accrued daily act/365 on GAV
OPEX_RATE = 0.0020  # annual operating expense accrual
PERF_FEE_RATE = 0.20  # over high-water mark, crystallized month-end

COMMISSION_BPS = 1.0
SLIPPAGE_BPS = 2.0
REBALANCE_EVERY = 5

NAV_TOLERANCE_BPS = 0.5  # admin vs internal NAV/share tolerance
CASH_TOLERANCE = 1.00  # dollars
PRICE_TOLERANCE = 0.0001  # relative

# Capital activity: (business-day index, amount; positive = subscription)
CAPITAL_FLOWS = [(130, 5_000_000.0), (380, -3_000_000.0)]

SLEEVES = {
    "Momentum": ["AAPL", "MSFT", "NVDA", "AMZN", "META"],
    "MeanReversion": ["JPM", "BAC", "GS", "MS", "C"],
    "StatArb": ["XOM", "CVX", "COP", "PG", "KO"],
}

DIVIDEND_TICKERS = {"JPM": 0.006, "XOM": 0.008, "CVX": 0.009, "PG": 0.006, "KO": 0.007, "MSFT": 0.002}
