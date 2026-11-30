"""
Gap-Ups in Downtrends: do gap-ups in stocks that recently crashed behave
differently? Prompted by SUPRIYA on 27 Nov 2026 (results-day -20% on 6 Nov,
three weeks of base, then a 4.5% gap that kept rising).

Crash = a single session down 10%+ (also 15%+) within the prior 30 sessions.
Results crash = the crash session had a Results / Board outcome filing
(data/cache/filings_hist, Apr 2024 - Oct 2026). Same trade as gap_traits.py:
short 09:20, cover 15:15, after cost; positive = the short made money.

Run: ~/anaconda3/bin/python attic/gap_crash.py 2>/dev/null
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gap_traits import build  # noqa: E402
from tab_audit import CACHE, load  # noqa: E402

LOOKBACK = 30
RESULTS = {"Results", "Board outcome"}


def results_days() -> set[tuple]:
    out = set()
    folder = os.path.join(CACHE, "filings_hist")
    for f in os.listdir(folder):
        day = pd.Timestamp(f[:10])
        for sym, rows in json.load(open(os.path.join(folder, f))).items():
            if any(r.get("category") in RESULTS for r in rows):
                out.add((day, sym))
    return out


def line(name: str, s: pd.DataFrame, mid) -> None:
    if len(s) < 25:
        print(f"  {name:<42} n={len(s):>5}  (too few)")
        return
    a, b = s[s.date < mid].ret, s[s.date >= mid].ret
    print(f"  {name:<42} n={len(s):>5}  median {100*s.ret.median():+5.2f}%  avg {100*s.ret.mean():+5.2f}%  "
          f"win {100*(s.ret > 0).mean():3.0f}%  blow-ups {100*(s.ret < -0.05).mean():4.1f}%  "
          f"halves {100*a.median():+.2f} / {100*b.median():+.2f}")


def main() -> None:
    d = load()[["symbol", "date", "ret"]].copy()
    res = results_days()
    covered = (d.date >= pd.Timestamp("2024-04-15")) & (d.date <= pd.Timestamp("2026-10-14"))
    d["res_day"] = [(t, s) in res for t, s in zip(d.date, d.symbol)]
    g = d.groupby("symbol", sort=False)
    for thr in (0.10, 0.15):
        crash = (d.ret <= -thr).astype(int)
        rcrash = ((d.ret <= -thr) & d.res_day).astype(int)
        # Prior LOOKBACK sessions, excluding the gap day itself.
        d[f"crash{int(thr*100)}"] = crash.groupby(d.symbol).transform(
            lambda s: s.shift(1).rolling(LOOKBACK, min_periods=1).max()).fillna(0) > 0
        d[f"rcrash{int(thr*100)}"] = rcrash.groupby(d.symbol).transform(
            lambda s: s.shift(1).rolling(LOOKBACK, min_periods=1).max()).fillna(0) > 0
    d["covered"] = covered

    r = build().merge(d.drop(columns=["ret", "res_day"]), on=["symbol", "date"], how="left")
    mid = r.date.min() + (r.date.max() - r.date.min()) / 2
    r = r.sort_values(["date", "gap"], ascending=[True, False])
    r["top"] = r.groupby("date").cumcount() < 5
    print(f"{len(r)} downtrend gap-ups; crash look-back {LOOKBACK} sessions; positive = the short made money\n")

    for label, s in [("every candidate", r), ("top 5 by gap", r[r.top])]:
        print(label)
        line("all", s, mid)
        for thr in (10, 15):
            line(f"crashed {thr}%+ in prior {LOOKBACK} sessions", s[s[f"crash{thr}"]], mid)
            line(f"  no such crash", s[~s[f"crash{thr}"]], mid)
        c = s[s.covered]
        line("results-day crash 10%+ (filings covered)", c[c.rcrash10], mid)
        line("non-results crash 10%+ (filings covered)", c[c.crash10 & ~c.rcrash10], mid)
        line("results-day crash 15%+ (filings covered)", c[c.rcrash15], mid)
        line("  crash 10%+ and early volume >= 40%", s[s.crash10 & (s.early_vol >= 0.4)], mid)
        line("  no crash and early volume >= 40%", s[~s.crash10 & (s.early_vol >= 0.4)], mid)
        print()


if __name__ == "__main__":
    main()
