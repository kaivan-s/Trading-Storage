"""
Gap-Ups in Downtrends: do bulk/block deals or volume build-up before the gap
tell the fade apart? Prompted by SUPRIYA (27 Nov 2026).

Known by 09:20 on the gap day (deals are posted after each close):
  deal_prev    any bulk/block deal on the previous session
  buy_5/20     a net buyer (client not on both sides that day) in the prior 5/20 sessions
  sell_5/20    a net seller in the prior 5/20 sessions
  vol_prev     previous session volume / the 20 sessions before it
  vol_5        prior 5 sessions' average volume / the 20 sessions before them
  deliv_prev   previous session delivery % minus its prior 20-session average
Known only after the close (explains, cannot select):
  deal_day     a deal on the gap day itself; buy_day / sell_day by net side

Same trade as gap_traits.py (short 09:20, cover 15:15, after cost);
positive = the short made money.

Run: ~/anaconda3/bin/python attic/gap_deals.py 2>/dev/null
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from deals_hist import load as load_deals  # noqa: E402
from gap_crash import line  # noqa: E402
from gap_traits import build  # noqa: E402
from tab_audit import load  # noqa: E402


def deal_days() -> pd.DataFrame:
    """Per symbol-session: any deal, and whether directional money bought or sold."""
    x = load_deals().dropna(subset=["qty", "price"])
    x["val"] = x.qty * x.price * np.where(x.side == "BUY", 1, -1)
    per_client = x.groupby(["symbol", "date", "client"]).agg(net=("val", "sum"), sides=("side", "nunique"))
    directional = per_client[per_client.sides == 1].groupby(["symbol", "date"]).net.sum()
    out = x.groupby(["symbol", "date"]).size().rename("n").to_frame().join(directional.rename("net"))
    out["any"] = True
    out["buy"] = out.net.fillna(0) > 0
    out["sell"] = out.net.fillna(0) < 0
    return out[["any", "buy", "sell"]].reset_index()


def prior(s: pd.Series, sym: pd.Series, n: int) -> pd.Series:
    return s.astype(float).groupby(sym).transform(lambda v: v.shift(1).rolling(n, min_periods=1).max()).fillna(0) > 0


def main() -> None:
    d = load()[["symbol", "date", "volume", "deliv_pct"]].sort_values(["symbol", "date"]).reset_index(drop=True)
    d = d.merge(deal_days(), on=["symbol", "date"], how="left")
    for c in ("any", "buy", "sell"):
        d[c] = d[c].fillna(False).astype(bool)
    g = d.groupby("symbol", sort=False)
    v = g.volume
    base20 = v.transform(lambda s: s.shift(1).rolling(20, min_periods=15).mean())
    d["vol_prev"] = (d.volume / base20).groupby(d.symbol).shift(1)
    d["vol_5"] = v.transform(lambda s: s.shift(1).rolling(5).mean()) / v.transform(
        lambda s: s.shift(6).rolling(20, min_periods=15).mean())
    dl = g.deliv_pct
    d["deliv_prev"] = dl.shift(1) - dl.transform(lambda s: s.shift(2).rolling(20, min_periods=10).mean())
    d["deal_prev"] = d.groupby("symbol")["any"].shift(1).fillna(False).astype(bool)
    for n in (5, 20):
        d[f"buy_{n}"] = prior(d.buy, d.symbol, n)
        d[f"sell_{n}"] = prior(d.sell, d.symbol, n)
    d = d.rename(columns={"any": "deal_day", "buy": "buy_day", "sell": "sell_day"})

    r = build().merge(d.drop(columns=["volume", "deliv_pct"]), on=["symbol", "date"], how="left")
    mid = r.date.min() + (r.date.max() - r.date.min()) / 2
    r = r.sort_values(["date", "gap"], ascending=[True, False])
    r["top"] = r.groupby("date").cumcount() < 5
    print(f"{len(r)} downtrend gap-ups, {r.date.min():%b %Y} - {r.date.max():%b %Y}; positive = the short made money\n")

    for label, s in [("every candidate", r), ("top 5 by gap", r[r.top])]:
        print(f"== {label}")
        line("all", s, mid)
        print(" deals before the gap (known at 09:20)")
        line("deal on the previous session", s[s.deal_prev.fillna(False)], mid)
        for n in (5, 20):
            line(f"net buyer in prior {n} sessions", s[s[f"buy_{n}"].fillna(False)], mid)
            line(f"net seller in prior {n} sessions", s[s[f"sell_{n}"].fillna(False)], mid)
        line("no deal in prior 20 sessions", s[~s.buy_20.fillna(False) & ~s.sell_20.fillna(False)], mid)
        print(" volume before the gap (known at 09:20)")
        for lo, hi in [(0, 0.7), (0.7, 1.5), (1.5, 3), (3, np.inf)]:
            line(f"previous session volume {lo}-{hi}x", s[(s.vol_prev >= lo) & (s.vol_prev < hi)], mid)
        for lo, hi in [(0, 0.8), (0.8, 1.5), (1.5, np.inf)]:
            line(f"prior 5 sessions volume {lo}-{hi}x", s[(s.vol_5 >= lo) & (s.vol_5 < hi)], mid)
        for lo, hi in [(-np.inf, -10), (-10, 10), (10, np.inf)]:
            line(f"previous delivery % vs avg {lo}..{hi} pts", s[(s.deliv_prev >= lo) & (s.deliv_prev < hi)], mid)
        print(" deals on the gap day (known only after the close)")
        line("net buyer on the gap day", s[s.buy_day.fillna(False)], mid)
        line("net seller on the gap day", s[s.sell_day.fillna(False)], mid)
        line("any deal on the gap day", s[s.deal_day.fillna(False)], mid)
        line("no deal on the gap day", s[~s.deal_day.fillna(False)], mid)
        print()


if __name__ == "__main__":
    main()
