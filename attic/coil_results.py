"""
Coils with results due soon vs not. Asked 2 Dec 2026 after the movers
check showed results behind both big coil pops and big coil drops.

Results day = a Results / Board outcome / Integrated Filing- Financial filing
in data/cache/filings_hist (Apr 2024 - Oct 2026), mapped to the next session.
The actual filing date stands in for the announced date: companies give prior
notice of the board meeting, and the season is predictable.

Coils use the live gates (52-week rule). Same ruler as algo_audit.py: next
open entry, excess over the mean liquid stock, cooldown = horizon. Coil days
from Aug 2024 to mid Sep 2026 so the 20-session look-ahead stays inside the
filings coverage.

    ~/anaconda3/bin/python attic/algo_audit.py build      # once
    ~/anaconda3/bin/python attic/coil_results.py 2>/dev/null
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import algo_audit as aa  # noqa: E402
from coil_traits import stats  # noqa: E402

aa.H = (20, 40)
P = aa.P
FILINGS = Path(__file__).resolve().parents[1] / "data" / "cache" / "filings_hist"
RESULTS = {"Results", "Board outcome", "Integrated Filing- Financial"}


def results_days() -> pd.DataFrame:
    rows = []
    for f in os.listdir(FILINGS):
        day = pd.Timestamp(f[:10])
        for sym, items in json.load(open(FILINGS / f)).items():
            if any(r.get("category") in RESULTS for r in items):
                rows.append((sym, day))
    return pd.DataFrame(rows, columns=["symbol", "rdate"]).drop_duplicates()


def main() -> None:
    d = aa.forward(pd.read_parquet(aa.FEAT))
    d = d.sort_values(["symbol", "date"]).reset_index(drop=True)
    g = d.groupby("symbol", sort=False)
    d["pos250"] = d["adj"] / g["adj_high"].transform(lambda s: s.rolling(250, min_periods=150).max())
    coil = (d["liquid"] & (d["date"] >= "2024-08-01") & (d["date"] <= "2026-09-15")
            & (d["adj"] >= P.min_price) & (d["adj"] > d["ema50"]) & (d["ema50"] > d["ema200"])
            & d["pos250"].between(P.near_high_min, P.near_high_max)
            & d["rsi"].between(P.rsi_low, P.rsi_high) & (d["ext_ema20"].abs() <= P.max_ext_ema20)
            & (d["vol_ratio"] <= P.vol_dryup_max) & (d["range20"] <= P.range_max)).fillna(False)

    sessions = np.sort(d["date"].unique())
    idx = {pd.Timestamp(t): i for i, t in enumerate(sessions)}
    r = results_days()
    r["ri"] = np.searchsorted(sessions, r["rdate"].values)
    by_sym = r.groupby("symbol")["ri"].apply(lambda s: np.sort(s.values)).to_dict()
    di = d["date"].map(idx).values
    nxt = np.full(len(d), np.nan)
    prv = np.full(len(d), np.nan)
    for i in np.flatnonzero(coil.values):
        arr = by_sym.get(d.at[i, "symbol"])
        if arr is None:
            continue
        k = np.searchsorted(arr, di[i], side="right")
        if k < len(arr):
            nxt[i] = arr[k] - di[i]
        if k > 0:
            prv[i] = di[i] - arr[k - 1]
    d["to_res"], d["since_res"] = nxt, prv
    mid = d.loc[coil, "date"].sort_values().unique()
    mid = mid[len(mid) // 2]
    strong = d["mom12_1"] >= 0.26

    def line(lab, m):
        cells = []
        for h in aa.H:
            n, mu, bt, a, b = stats(d, m, h, mid)
            cells.append(f"{h}d n={n:>5,} {mu:+6.2f}% beat {bt:3.0f}% [{a:+.2f}/{b:+.2f}]")
        k = aa.cooldown(d, m & d["x20"].notna(), 20)
        x = d.loc[k, "x20"] * 100
        cells.append(f"20d: <-10% {100*(x < -10).mean():4.1f}%  >+10% {100*(x > 10).mean():4.1f}%  sd {x.std():4.1f}")
        print(f"{lab:<46}" + "  ".join(cells))

    due10 = d["to_res"].between(1, 10)
    due20 = d["to_res"].between(11, 20)
    after = d["since_res"].between(0, 15) & ~due10
    none = ~due10 & ~due20 & ~after
    for lab, base in [("ALL COILS", coil), ("STRONG-MOMENTUM COILS", coil & strong)]:
        print(f"== {lab}")
        line("all", base)
        line("results due in 1-10 sessions", base & due10)
        line("results due in 11-20 sessions", base & due20)
        line("results out in the last 15 sessions", base & after)
        line("no results within 20 either side", base & none)
        print()


if __name__ == "__main__":
    main()
