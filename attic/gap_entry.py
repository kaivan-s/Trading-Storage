"""
Gap-Ups in Downtrends: is 09:20 too early to short? Prompted 30 Nov 2026
(SGFIN, NRBBEARING kept rising after the open).

Same trades as gap_traits.py; only the entry changes. Exit 15:15 (close of
the 15:10 bar), after cost; positive = the short made money.
  fixed     open of the bar at that time
  break     first bar after 09:25 that trades below the 09:15-09:20 low (by 11:00, else no trade)
  red       first 5-minute bar from 09:20 that closes below its open (by 11:00); enter at its close

Run: ~/anaconda3/bin/python attic/gap_entry.py 2>/dev/null
"""
from __future__ import annotations

import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gap_crash import line  # noqa: E402
from gap_traits import BARS, build  # noqa: E402
from tab_audit import COST  # noqa: E402

FIXED = ["09:15", "09:20", "09:25", "09:30", "09:45", "10:00", "10:30", "11:00"]


def main() -> None:
    r = build()
    r = r.sort_values(["date", "gap"], ascending=[True, False])
    r["top"] = r.groupby("date").cumcount() < 5
    bars = pd.read_parquet(BARS)
    bars["hhmm"] = bars.ts.dt.strftime("%H:%M")
    by = {k: b.sort_values("ts") for k, b in bars.groupby(["symbol", "date"])}

    rows = []
    for t in r.itertuples():
        b = by[(t.symbol, t.date)]
        exit_px = b[b.hhmm <= "15:10"].c.iloc[-1]
        at = b.set_index("hhmm")
        e20 = at.o.get("09:20")
        if e20 is None:
            continue
        row = {"date": t.date, "top": t.top}
        for hm in FIXED:
            px = at.o.get(hm)
            row[hm] = 1 - exit_px / px - COST if px else None
        morning = b[(b.hhmm >= "09:20") & (b.hhmm < "11:00")]
        row["peak"] = morning.h.max() / e20 - 1
        low10 = b[b.hhmm <= "09:20"].l.min()
        brk = b[(b.hhmm >= "09:25") & (b.hhmm < "11:00") & (b.l < low10)]
        row["break"] = 1 - exit_px / min(low10, brk.o.iloc[0]) - COST if len(brk) else None
        red = morning[morning.c < morning.o]
        row["red"] = 1 - exit_px / red.c.iloc[0] - COST if len(red) else None
        rows.append(row)
    x = pd.DataFrame(rows)
    mid = x.date.min() + (x.date.max() - x.date.min()) / 2
    print(f"{len(x)} downtrend gap-ups; exit 15:15 after cost; positive = the short made money\n")

    for label, s in [("every candidate", x), ("top 5 by gap", x[x.top])]:
        print(f"== {label}")
        print(f"  highest point 09:20-11:00 vs entry: median {100*s.peak.median():+.2f}%, "
              f"above +2% in {100*(s.peak > 0.02).mean():.0f}%")
        for hm in FIXED:
            line(f"short at {hm}", s.dropna(subset=[hm]).assign(ret=lambda d: d[hm]), mid)
        line("short on a break of the 09:15-09:20 low", s.dropna(subset=["break"]).assign(ret=lambda d: d["break"]), mid)
        print(f"    (triggered on {100*s['break'].notna().mean():.0f}% of days)")
        line("short at the first red 5-minute bar", s.dropna(subset=["red"]).assign(ret=lambda d: d["red"]), mid)
        print()


if __name__ == "__main__":
    main()
