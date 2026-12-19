"""Three-way reconciliation (internal vs prime broker vs administrator) and NAV verification."""
from __future__ import annotations

import pandas as pd

from config import CASH_TOLERANCE, NAV_TOLERANCE_BPS, PRICE_TOLERANCE


def reconcile_trades(internal: pd.DataFrame, pb: pd.DataFrame, admin: pd.DataFrame) -> pd.DataFrame:
    breaks: list[dict] = []
    key_cols = ["trade_id", "trade_date", "ticker"]

    counts = pb["trade_id"].value_counts()
    for tid in counts[counts > 1].index:
        r = internal[internal["trade_id"] == tid].iloc[0]
        breaks.append(dict(trade_id=tid, trade_date=r.trade_date, ticker=r.ticker, counterparty="PB",
                           break_type="duplicate_at_pb", field="trade_id", internal=1, counterparty_value=int(counts[tid])))

    pb_u = pb.drop_duplicates("trade_id")
    m = internal.merge(pb_u, on="trade_id", how="outer", suffixes=("", "_pb"), indicator=True)
    for _, r in m[m["_merge"] == "left_only"].iterrows():
        breaks.append(dict(trade_id=r.trade_id, trade_date=r.trade_date, ticker=r.ticker, counterparty="PB",
                           break_type="missing_at_pb", field="trade", internal=r.quantity, counterparty_value=None))
    for _, r in m[m["_merge"] == "right_only"].iterrows():
        breaks.append(dict(trade_id=r.trade_id, trade_date=r.trade_date_pb, ticker=r.ticker_pb, counterparty="PB",
                           break_type="missing_internal", field="trade", internal=None, counterparty_value=r.quantity_pb))
    both = m[m["_merge"] == "both"]
    for _, r in both[both["quantity"] != both["quantity_pb"]].iterrows():
        breaks.append(dict(trade_id=r.trade_id, trade_date=r.trade_date, ticker=r.ticker, counterparty="PB",
                           break_type="quantity_mismatch", field="quantity", internal=r.quantity,
                           counterparty_value=r.quantity_pb))
    rel = (both["price_pb"] - both["price"]).abs() / both["price"]
    for _, r in both[rel > PRICE_TOLERANCE].iterrows():
        breaks.append(dict(trade_id=r.trade_id, trade_date=r.trade_date, ticker=r.ticker, counterparty="PB",
                           break_type="price_mismatch", field="price", internal=r.price, counterparty_value=r.price_pb))

    ma = internal[key_cols + ["commission"]].merge(admin[["trade_id", "commission"]], on="trade_id",
                                                   suffixes=("", "_admin"))
    for _, r in ma[(ma["commission"] - ma["commission_admin"]).abs() > 0.01].iterrows():
        breaks.append(dict(trade_id=r.trade_id, trade_date=r.trade_date, ticker=r.ticker, counterparty="ADMIN",
                           break_type="commission_mismatch", field="commission", internal=r.commission,
                           counterparty_value=r.commission_admin))
    cols = ["trade_id", "trade_date", "ticker", "counterparty", "break_type", "field", "internal", "counterparty_value"]
    if not breaks:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame(breaks)[cols].sort_values(["trade_date", "trade_id"]).reset_index(drop=True)


def detection_metrics(found: pd.DataFrame, manifest: pd.DataFrame, layer: str, key_col: str) -> dict:
    truth = manifest[manifest["layer"] == layer]
    t = set(zip(truth["key"], truth["break_type"]))
    f = set(zip(found[key_col].astype(str), found["break_type"])) if len(found) else set()
    tp = len(t & f)
    precision = tp / len(f) if f else 1.0
    recall = tp / len(t) if t else 1.0
    return dict(layer=layer, injected=len(t), flagged=len(f), true_positive=tp,
                precision=round(precision, 4), recall=round(recall, 4))


def _episodes(diff: pd.DataFrame, value_col: str) -> pd.DataFrame:
    """Collapse daily breaks into open/close episodes per ticker."""
    rows = []
    for tkr, g in diff.groupby("ticker"):
        g = g.sort_values("date")
        gap = g["date"].diff().dt.days.fillna(0) > 5
        for _, ep in g.groupby(gap.cumsum()):
            rows.append(dict(ticker=tkr, first_seen=ep["date"].min(), last_seen=ep["date"].max(),
                             days_open=len(ep), max_abs_diff=ep[value_col].abs().max()))
    return pd.DataFrame(rows)


def reconcile_positions(internal_pos: pd.DataFrame, pb_pos: pd.DataFrame, trade_breaks: pd.DataFrame) -> pd.DataFrame:
    diff = (pb_pos - internal_pos).stack().rename("qty_diff").reset_index()
    diff.columns = ["date", "ticker", "qty_diff"]
    diff = diff[diff["qty_diff"] != 0]
    if diff.empty:
        return pd.DataFrame(columns=["ticker", "first_seen", "last_seen", "days_open", "max_abs_diff", "root_cause"])
    eps = _episodes(diff, "qty_diff")
    pb_tb = trade_breaks[trade_breaks["counterparty"] == "PB"]

    def cause(r):
        hit = pb_tb[(pb_tb["ticker"] == r.ticker) & (pb_tb["trade_date"] <= r.first_seen)]
        hit = hit[hit["break_type"].isin(["missing_at_pb", "quantity_mismatch", "duplicate_at_pb"])]
        return ", ".join(f"{a} ({b})" for a, b in zip(hit["trade_id"], hit["break_type"])) or "unexplained"

    eps["root_cause"] = eps.apply(cause, axis=1)
    return eps.sort_values("first_seen").reset_index(drop=True)


def reconcile_cash(internal_cash: pd.Series, pb_cash: pd.Series) -> pd.DataFrame:
    df = pd.DataFrame({"internal": internal_cash, "prime_broker": pb_cash})
    df["diff"] = df["prime_broker"] - df["internal"]
    df["break"] = df["diff"].abs() > CASH_TOLERANCE
    # A new break event is a day the unexplained difference changes, not every day it stays open.
    df["new_event"] = df["diff"].diff().fillna(df["diff"]).abs() > CASH_TOLERANCE
    return df


def explain_cash_events(cash: pd.DataFrame, trade_breaks: pd.DataFrame) -> pd.DataFrame:
    pb_tb = trade_breaks[trade_breaks["counterparty"] == "PB"]
    rows = []
    for d, r in cash[cash["new_event"]].iterrows():
        hits = pb_tb[pb_tb["trade_date"] == d]
        rows.append(dict(date=d, change=r["diff"] - (cash["diff"].shift(1).fillna(0.0).at[d]),
                         cumulative_diff=r["diff"],
                         root_cause=", ".join(f"{a} ({b})" for a, b in zip(hits["trade_id"], hits["break_type"]))
                         or "unexplained"))
    return pd.DataFrame(rows)


def verify_nav(internal: pd.DataFrame, admin: pd.DataFrame) -> pd.DataFrame:
    comps = ["market_value", "cash", "mgmt_fee_accrued", "opex_accrued", "perf_fee_accrued"]
    out = pd.DataFrame(index=internal.index)
    out["internal_navps"] = internal["nav_per_share"]
    out["admin_navps"] = admin["nav_per_share"]
    out["diff_bps"] = (out["admin_navps"] / out["internal_navps"] - 1.0) * 1e4
    out["flag"] = out["diff_bps"].abs() > NAV_TOLERANCE_BPS
    for c in comps:
        sign = -1.0 if c.endswith("accrued") else 1.0
        out[f"{c}_impact"] = sign * (admin[c] - internal[c])
    impact_cols = [f"{c}_impact" for c in comps]
    # Component-level control: recompute each NAV line and flag any dollar difference,
    # which catches fee/expense errors early in the month while they are still below the NAV tolerance.
    out["component_flag"] = out[impact_cols].abs().max(axis=1) > CASH_TOLERANCE
    out["any_flag"] = out["flag"] | out["component_flag"]
    out["primary_driver"] = out[impact_cols].abs().idxmax(axis=1).str.replace("_impact", "", regex=False)
    out.loc[~out["any_flag"], "primary_driver"] = ""
    return out


NAV_DRIVER_FOR = {
    "stale_price": "market_value",
    "mgmt_fee_rate": "mgmt_fee_accrued",
    "opex_not_accrued": "opex_accrued",
    "dividend_not_booked": "cash",
}


def nav_detection_metrics(ver: pd.DataFrame, manifest: pd.DataFrame) -> dict:
    truth = manifest[manifest["layer"] == "nav"].copy()
    truth_dates = set(truth["key"])

    def score(col: str) -> tuple[int, int, float, float]:
        flagged = set(str(d.date()) for d in ver.index[ver[col]])
        tp = len(truth_dates & flagged)
        prec = tp / len(flagged) if flagged else 1.0
        rec = tp / len(truth_dates) if truth_dates else 1.0
        return len(flagged), tp, round(prec, 4), round(rec, 4)

    n_tol, tp_tol, p_tol, r_tol = score("flag")
    n_all, tp_all, p_all, r_all = score("any_flag")
    # Driver attribution is scored on days with a single injected error type.
    single = truth.groupby("key")["break_type"].nunique()
    single = truth[truth["key"].isin(single[single == 1].index)].drop_duplicates("key")
    drv_ok = sum(
        1 for _, r in single.iterrows()
        if ver.at[pd.Timestamp(r.key), "primary_driver"] == NAV_DRIVER_FOR[r.break_type]
    )
    return dict(layer="nav", injected=len(truth_dates),
                tolerance_only=dict(flagged=n_tol, true_positive=tp_tol, precision=p_tol, recall=r_tol),
                with_component_check=dict(flagged=n_all, true_positive=tp_all, precision=p_all, recall=r_all),
                precision=p_all, recall=r_all,
                driver_attribution_accuracy=round(drv_ok / len(single), 4) if len(single) else 1.0)
