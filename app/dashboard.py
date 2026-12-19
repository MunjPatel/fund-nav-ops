"""Streamlit dashboard: Fund NAV & Performance Ops (reads committed artifacts in outputs/)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "shared"))
from plot_theme import COLORS, apply_plotly_theme  # noqa: E402

OUT = ROOT / "outputs"

st.set_page_config(page_title="Fund NAV & Performance Ops", page_icon="📒", layout="wide")
st.markdown(f"<style>.stApp {{background-color:{COLORS['bg']}; color:{COLORS['text']};}}</style>",
            unsafe_allow_html=True)


@st.cache_data
def load():
    rd = lambda n, **k: pd.read_csv(OUT / n, **k)  # noqa: E731
    return dict(
        meta=json.loads((OUT / "meta.json").read_text()),
        summary=rd("summary.csv"),
        nav=rd("nav_daily.csv", index_col=0, parse_dates=True),
        rets=rd("daily_returns.csv", index_col=0, parse_dates=True),
        trade_breaks=rd("trade_breaks.csv"),
        pos_breaks=rd("position_breaks.csv"),
        cash=rd("cash_recon.csv", index_col=0, parse_dates=True),
        cash_events=rd("cash_events.csv"),
        nav_check=rd("nav_verification.csv", index_col=0, parse_dates=True),
        manifest=rd("break_manifest.csv"),
        monthly=rd("monthly_returns.csv", index_col=0),
        stats=rd("risk_stats.csv"),
        sleeves=rd("sleeve_attribution.csv", index_col=0),
    )


d = load()
m = d["meta"]
st.title("📒 Fund NAV & Performance Ops")
st.caption("Three-way reconciliation (internal · prime broker · administrator) → NAV verification → "
           "performance reporting, scored against injected breaks with known ground truth.")

c = st.columns(5)
c[0].metric("Ending NAV/share", f"{d['nav']['nav_per_share'].iloc[-1]:.2f}")
c[1].metric("Net TWR (ITD)", f"{m['net']['total_return']:.2%}", f"gross {m['gross']['total_return']:.2%}")
c[2].metric("IRR (money-weighted)", f"{m['mwr']:.2%}")
c[3].metric("Trade-break recall", f"{m['trade_detection']['recall']:.0%}",
            f"precision {m['trade_detection']['precision']:.0%}")
c[4].metric("NAV-check recall", f"{m['nav_detection']['recall']:.0%}",
            f"tolerance only {m['nav_detection']['tolerance_only']['recall']:.0%}")

tabs = st.tabs(["Reconciliation", "NAV verification", "Performance", "Sleeve attribution", "Report pack"])

with tabs[0]:
    st.subheader("Trade breaks (internal vs PB vs admin)")
    tb = d["trade_breaks"]
    fig = px.histogram(tb, x="break_type", color="counterparty", title="Breaks by type",
                       color_discrete_sequence=[COLORS["accent"], COLORS["warn"]])
    st.plotly_chart(apply_plotly_theme(fig), use_container_width=True)
    st.dataframe(tb, use_container_width=True, hide_index=True)
    st.subheader("Position break episodes, traced to root-cause trades")
    st.dataframe(d["pos_breaks"], use_container_width=True, hide_index=True)
    st.subheader("Prime-broker cash difference")
    fig = go.Figure(go.Scatter(x=d["cash"].index, y=d["cash"]["diff"], line=dict(color=COLORS["danger"])))
    fig.update_layout(title="PB minus internal cash ($)")
    st.plotly_chart(apply_plotly_theme(fig), use_container_width=True)
    st.dataframe(d["cash_events"], use_container_width=True, hide_index=True)

with tabs[1]:
    nc = d["nav_check"]
    st.markdown(
        f"A 0.5 bp NAV/share tolerance alone catches **{m['nav_detection']['tolerance_only']['recall']:.0%}** of "
        f"admin error days. Recomputing each NAV component lifts recall to "
        f"**{m['nav_detection']['with_component_check']['recall']:.0%}**."
    )
    colors = [COLORS["danger"] if f else (COLORS["warn"] if cf else COLORS["muted"])
              for f, cf in zip(nc["flag"], nc["component_flag"])]
    fig = go.Figure(go.Bar(x=nc.index, y=nc["diff_bps"], marker_color=colors))
    fig.add_hline(y=0.5, line_dash="dash", line_color=COLORS["warn"])
    fig.add_hline(y=-0.5, line_dash="dash", line_color=COLORS["warn"])
    fig.update_layout(title="Admin minus internal NAV/share (bps); red = outside tolerance, amber = component-only")
    st.plotly_chart(apply_plotly_theme(fig), use_container_width=True)
    flagged = nc[nc["any_flag"]].copy()
    st.dataframe(flagged.round(4), use_container_width=True)
    st.subheader("Injected admin errors (ground truth)")
    st.dataframe(d["manifest"][d["manifest"]["layer"] == "nav"], use_container_width=True, hide_index=True)

with tabs[2]:
    r = d["rets"]
    fig = go.Figure()
    fig.add_scatter(x=r.index, y=(1 + r["gross"]).cumprod(), name="Gross", line=dict(color=COLORS["accent2"]))
    fig.add_scatter(x=r.index, y=(1 + r["net"]).cumprod(), name="Net", line=dict(color=COLORS["accent"]))
    fig.update_layout(title="Growth of $1: gross vs net of fees")
    st.plotly_chart(apply_plotly_theme(fig), use_container_width=True)
    st.subheader("Monthly net returns")
    st.dataframe(d["monthly"].style.format("{:.2%}"), use_container_width=True)
    st.subheader("Risk statistics")
    st.dataframe(d["stats"].set_index("metric").style.format("{:.4f}"), use_container_width=True)
    p = m["periods"]
    st.caption(f"As of {p['as_of']}: daily {p['daily']:.2%} · MTD {p['mtd']:.2%} · YTD {p['ytd']:.2%}")

with tabs[3]:
    s = d["sleeves"]
    fig = px.bar(s, x=s.index, y=list(s.columns), title="Monthly contribution to return by sleeve",
                 color_discrete_sequence=[COLORS["accent"], COLORS["accent2"], COLORS["warn"]])
    st.plotly_chart(apply_plotly_theme(fig), use_container_width=True)
    st.dataframe(s.style.format("{:.2%}"), use_container_width=True)

with tabs[4]:
    st.dataframe(d["summary"], use_container_width=True, hide_index=True)
    pack = OUT / "fund_ops_pack.xlsx"
    if pack.exists():
        st.download_button("Download Excel management pack", pack.read_bytes(), file_name="fund_ops_pack.xlsx")
