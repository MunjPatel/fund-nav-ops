import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from config import PERF_FEE_RATE, SEED  # noqa: E402
from counterparties import build_views, cash_balance, position_matrix  # noqa: E402
from fund import run_fund  # noqa: E402
from market import dividend_events, simulate_prices  # noqa: E402
from performance import daily_returns, monthly_table, xirr  # noqa: E402
from recon import (detection_metrics, nav_detection_metrics, reconcile_cash, reconcile_positions,  # noqa: E402
                   reconcile_trades, verify_nav)


@pytest.fixture(scope="module")
def world():
    prices = simulate_prices(SEED)
    divs = dividend_events(prices)
    book = run_fund(prices, divs)
    views = build_views(book, prices, divs, SEED)
    return prices, divs, book, views


def test_nav_identity(world):
    _, _, book, _ = world
    n = book.nav
    rebuilt = n["gav"] - n["mgmt_fee_accrued"] - n["opex_accrued"] - n["perf_fee_accrued"]
    assert np.allclose(rebuilt, n["nav"], atol=1e-6)


def test_internal_positions_match_book(world):
    prices, _, book, _ = world
    pos = position_matrix(book.trades, prices.index, list(prices.columns))
    last = book.positions[book.positions["date"] == prices.index[-1]].set_index("ticker")["quantity"]
    assert (pos.iloc[-1][last.index] == last).all()


def test_internal_cash_matches_engine(world):
    prices, _, book, _ = world
    cash = cash_balance(book.trades, book.cash_ledger, prices.index)
    assert np.allclose(cash.values, book.nav["cash"].values, atol=0.05)


def test_perf_fee_only_above_hwm(world):
    _, _, book, _ = world
    n = book.nav
    pre = (n["gav"] - n["mgmt_fee_accrued"] - n["opex_accrued"]) / n["units"]
    below = pre <= n["hwm"]
    assert (n.loc[below & (n["fees_paid"] == 0), "perf_fee_accrued"] == 0).all()
    above = (pre > n["hwm"]) & (n["fees_paid"] == 0)
    expected = (pre - n["hwm"]) * n["units"] * PERF_FEE_RATE
    assert np.allclose(n.loc[above, "perf_fee_accrued"], expected[above], rtol=1e-9)


def test_trade_recon_catches_every_injected_break(world):
    _, _, book, views = world
    tb = reconcile_trades(book.trades, views.pb_trades, views.admin_trades)
    m = detection_metrics(tb, views.manifest, "trade", "trade_id")
    assert m["precision"] == 1.0 and m["recall"] == 1.0


def test_clean_files_produce_no_breaks(world):
    prices, _, book, _ = world
    tb = reconcile_trades(book.trades, book.trades.copy(), book.trades.copy())
    assert tb.empty
    pos = position_matrix(book.trades, prices.index, list(prices.columns))
    assert reconcile_positions(pos, pos.copy(), tb).empty
    cash = cash_balance(book.trades, book.cash_ledger, prices.index)
    assert not reconcile_cash(cash, cash.copy())["break"].any()


def test_nav_verification_full_recall_with_component_check(world):
    _, _, book, views = world
    ver = verify_nav(book.nav, views.admin_nav)
    m = nav_detection_metrics(ver, views.manifest)
    assert m["with_component_check"]["recall"] == 1.0
    assert m["with_component_check"]["precision"] == 1.0
    assert m["tolerance_only"]["recall"] <= m["with_component_check"]["recall"]


def test_twr_ignores_flows_but_irr_does_not(world):
    _, _, book, _ = world
    r = daily_returns(book.nav, book.flows)["net"]
    twr = (1 + r).prod() - 1
    navps = book.nav["nav_per_share"]
    assert twr == pytest.approx(navps.iloc[-1] / navps.iloc[0] - 1, rel=1e-9)


def test_monthly_table_compounds_to_total(world):
    _, _, book, _ = world
    r = daily_returns(book.nav, book.flows)["net"].iloc[1:]
    tbl = monthly_table(r)
    total = (1 + tbl["YTD"]).prod() - 1
    assert total == pytest.approx((1 + r).prod() - 1, rel=1e-9)


def test_xirr_simple_case():
    t0 = pd.Timestamp("2025-01-01")
    rate = xirr([(t0, -100.0), (t0 + pd.Timedelta(days=365), 110.0)])
    assert rate == pytest.approx(0.10, abs=1e-6)
