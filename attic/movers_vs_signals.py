"""
Insights movers (daily_movers, +/-5%) checked against what the app published.
Asked 2 Dec 2026.

  Gainers: was the stock in a published coil list (coiled_bases) in the 20
           sessions before the move? If not, which coil gate did it fail on
           the session before?
  Losers:  was it on that day's Gap-Ups in Downtrends list (gap_fade_log)?
           If not, which rule kept it off?
  Cross:   gainers that were on the Gap-Ups list (the short went wrong) and
           losers that were published coils (the coil failed).

Inputs are pulled from Supabase first (see the 2 Dec chat):
  data/cache/movers_hist.parquet, coils_published.parquet, gapfade_log.parquet

Run: ~/anaconda3/bin/python attic/movers_vs_signals.py 2>/dev/null
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "attic"))
import fetch  # noqa: E402
import panel as pnl  # noqa: E402
import stocks as stk  # noqa: E402
from tab_audit import load as tab_load  # noqa: E402

CACHE = ROOT / "data" / "cache"
LOOKBACK = 20
GATE_NAMES = {"f_price": "price", "f_trend": "uptrend", "f_pos": "near 52w high", "f_rsi": "RSI 45-68",
              "f_ext": "near 20-EMA", "f_vol": "volume dry-up", "f_range": "range <= 14%"}


def coil_gates(dates: list[pd.Timestamp]) -> pd.DataFrame:
    raw = fetch.load_history(pd.Timestamp.today().date(), 420, verbose=False)
    smap = pd.read_json(fetch.CACHE_DIR / "sector_map.json", orient="index").rename_axis("symbol").reset_index()
    stocks, _ = pnl.build(raw, smap, sector_level="basic_industry")
    cs = stk.add_indicators(stocks)
    out = []
    for d in dates:
        f = stk.gate_flags(cs, as_of=d)
        if not f.empty:
            out.append(f[["symbol", "date", "n_fail", *stk.FLAG_COLS, "range20", "pos_hi", "rsi", "vol_ratio"]])
    return pd.concat(out, ignore_index=True)


def pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def main() -> None:
    m = pd.read_parquet(CACHE / "movers_hist.parquet")
    m["date"] = pd.to_datetime(m["date"])
    cb = pd.read_parquet(CACHE / "coils_published.parquet")
    cb["scan_date"] = pd.to_datetime(cb["scan_date"])
    gl = pd.read_parquet(CACHE / "gapfade_log.parquet")
    gl["session_date"] = pd.to_datetime(gl["session_date"])

    sessions = sorted(set(cb["scan_date"]) | set(m["date"]))
    prev_of = {d: sessions[i - 1] for i, d in enumerate(sessions) if i}
    coil_days = cb.groupby("symbol")["scan_date"].apply(lambda s: sorted(s)).to_dict()

    def coiled_before(sym, day):
        i = sessions.index(day)
        lo = sessions[max(0, i - LOOKBACK)]
        return [d for d in coil_days.get(sym, []) if lo <= d < day]

    m["coil_before"] = [coiled_before(s, d) for s, d in zip(m.symbol, m.date)]
    m["was_coil"] = m.coil_before.str.len() > 0
    gl_key = set(zip(gl.session_date, gl.symbol))
    gl_top = set(zip(gl.session_date[gl["top"] == True], gl.symbol[gl["top"] == True]))  # noqa: E712
    m["gap_list"] = [(d, s) in gl_key for d, s in zip(m.date, m.symbol)]
    m["gap_top"] = [(d, s) in gl_top for d, s in zip(m.date, m.symbol)]

    # ---------------- gainers ----------------
    g = m[(m.side == "gainers") & (m.date >= cb.scan_date.min() + pd.Timedelta(days=7))].copy()
    print(f"== GAINERS (+5% or more), {g.date.min():%d %b} - {g.date.max():%d %b}, coil lists from "
          f"{cb.scan_date.min():%d %b}\n")
    for lab, s in [("+5 to +10%", g[g.ret < 0.10]), ("+10% or more", g[g.ret >= 0.10])]:
        print(f"  {lab:<14} {len(s):>5} moves; in a published coil list in the prior {LOOKBACK} sessions: "
              f"{int(s.was_coil.sum())} ({pct(s.was_coil.mean())})")
    caught = g[g.was_coil].sort_values("ret", ascending=False)
    print("\n  Caught (published coil before a +5% day), biggest first:")
    for r in caught.head(25).itertuples():
        print(f"    {r.date:%d %b} {r.symbol:<12} {100*r.ret:+5.1f}%  coil from {r.coil_before[0]:%d %b} "
              f"({len(r.coil_before)} lists)  driver: {r.driver}")
    print(f"\n  Driver labels, caught vs missed (+5%+):")
    dv = pd.crosstab(g.driver, g.was_coil, normalize="columns").rename(columns={True: "caught", False: "missed"})
    print((dv * 100).round(0).sort_values("missed", ascending=False).head(12).to_string())

    gates = coil_gates(sorted({prev_of[d] for d in g.date.unique() if d in prev_of}))
    g["prev"] = g.date.map(prev_of)
    miss = g[~g.was_coil].merge(gates, left_on=["symbol", "prev"], right_on=["symbol", "date"],
                                how="left", suffixes=("", "_g"))
    print(f"\n  Missed gainers, coil gates on the session before (+5%+: {len(miss)}, of which +10%+: "
          f"{int((miss.ret >= 0.10).sum())}):")
    elig = miss.n_fail.notna()
    print(f"    not in the coil universe (liquidity / history): {pct((~elig).mean())}")
    e = miss[elig]
    print(f"    failed gates: " + ", ".join(f"{k} {pct((e.n_fail == k).mean())}" for k in range(0, 7)))
    print(f"    gate failed (share of eligible missed gainers):")
    for c, name in GATE_NAMES.items():
        if c == "f_price":
            continue
        print(f"      {name:<16} {pct((~e[c].astype(bool)).mean())}")
    one = e[e.n_fail == 1].copy()
    one["missing"] = one[list(GATE_NAMES)].apply(lambda r: [GATE_NAMES[c] for c in GATE_NAMES if not r[c]][0], axis=1)
    print(f"    near-misses (failed exactly one gate): {len(one)}; which gate: "
          f"{one.missing.value_counts().to_dict()}")
    big = e[(e.ret >= 0.10) & (e.n_fail == 1)].merge(one[["symbol", "date", "missing"]], on=["symbol", "date"])
    for r in big.sort_values("ret", ascending=False).head(12).itertuples():
        print(f"      {r.date:%d %b} {r.symbol:<12} {100*r.ret:+5.1f}%  missed only: {r.missing:<14} "
              f"range {100*r.range20:4.1f}% vol {r.vol_ratio:.2f} RSI {r.rsi:.0f} pos {100*r.pos_hi:.0f}%  {r.driver}")
    trend_ok = e[e.f_trend.astype(bool)]
    print(f"    missed gainers already in an uptrend (trend gate passed): {pct(len(trend_ok) / max(len(e), 1))}")

    # ---------------- losers ----------------
    lz = m[(m.side == "losers") & (m.date >= gl.session_date.min())].copy()
    t = tab_load()[["symbol", "date", "gap", "A_prev", "sma50_prev", "fno", "prev_close", "to20"]]
    lz = lz.merge(t, on=["symbol", "date"], how="left", suffixes=("", "_t"))
    gp = lz["gap_t"].fillna(lz["gap"])
    print(f"\n== LOSERS (-5% or worse), {lz.date.min():%d %b} - {lz.date.max():%d %b} (Gap-Ups log period)\n")
    for lab, s in [("-5 to -10%", lz[lz.ret > -0.10]), ("-10% or worse", lz[lz.ret <= -0.10])]:
        print(f"  {lab:<14} {len(s):>5} moves; on the Gap-Ups list that day: {int(s.gap_list.sum())} "
              f"(top five {int(s.gap_top.sum())})")
    print(f"  opening gap of the losers: below 0% {pct((gp < 0).mean())}, 0-2% {pct(gp.between(0, 0.02, inclusive='left').mean())}, "
          f"2-9% {pct(gp.between(0.02, 0.09, inclusive='left').mean())}, 9%+ {pct((gp >= 0.09).mean())}")
    up = lz[gp.between(0.02, 0.09, inclusive="left")].copy()
    reasons = []
    for r in up.itertuples():
        if r.gap_list:
            reasons.append("on the list")
        elif r.fno:
            reasons.append("F&O stock")
        elif pd.notna(r.A_prev) and pd.notna(r.sma50_prev) and r.A_prev >= r.sma50_prev:
            reasons.append("above 50-day average (not a downtrend)")
        elif pd.notna(r.prev_close) and r.prev_close < 50:
            reasons.append("price under Rs 50")
        elif pd.notna(r.to20) and r.to20 < 1000:
            reasons.append("turnover under Rs 10 cr")
        elif r.band in (2, 5, "2", "5", 2.0, 5.0):
            reasons.append("5%/2% price band")
        else:
            reasons.append("other (ETF / data)")
    up["why"] = reasons
    print(f"\n  Losers that opened 2-9% up ({len(up)}): " + str(up.why.value_counts().to_dict()))
    for r in up[up.why != "on the list"].sort_values("ret").head(12).itertuples():
        print(f"    {r.date:%d %b} {r.symbol:<12} gap {100*(r.gap_t if pd.notna(r.gap_t) else r.gap):+4.1f}% "
              f"close {100*r.ret:+5.1f}%  kept off: {r.why:<40} {r.driver}")
    print(f"\n  Driver labels of losers that did NOT gap up (gap < 2%):")
    print((lz[gp < 0.02].driver.value_counts(normalize=True) * 100).round(0).head(10).to_string())

    # ---------------- cross ----------------
    cross_g = m[(m.side == "gainers") & m.gap_list]
    cross_l = m[(m.side == "losers") & m.was_coil]
    print(f"\n== CROSS\n  Gainers that were on the Gap-Ups list (short went wrong): {len(cross_g)} "
          f"(top five {int(cross_g.gap_top.sum())})")
    for r in cross_g.sort_values("ret", ascending=False).head(10).itertuples():
        print(f"    {r.date:%d %b} {r.symbol:<12} {100*r.ret:+5.1f}% gap {100*r.gap:+4.1f}% top={r.gap_top}  {r.driver}")
    print(f"  Losers that were published coils in the prior {LOOKBACK} sessions: {len(cross_l)}")
    for r in cross_l.sort_values("ret").head(10).itertuples():
        print(f"    {r.date:%d %b} {r.symbol:<12} {100*r.ret:+5.1f}%  coil from {r.coil_before[0]:%d %b}  {r.driver}")


if __name__ == "__main__":
    main()
