"""
Coil gates: are the numbers in stocks.CoilParams sensitive? One setting is
changed at a time around the live value; everything else stays live.
Asked 1 Dec 2026. Same ruler as algo_audit.py (next-open entry, excess over
the mean liquid stock, cooldown = horizon), Aug 2024 onward.

    ~/anaconda3/bin/python attic/algo_audit.py build      # once
    ~/anaconda3/bin/python attic/coil_params.py 2>/dev/null
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import algo_audit as aa  # noqa: E402
from coil_traits import stats  # noqa: E402

aa.H = (20, 40)
P = aa.P


def main() -> None:
    d = aa.forward(pd.read_parquet(aa.FEAT))
    d = d.sort_values(["symbol", "date"]).reset_index(drop=True)
    g = d.groupby("symbol", sort=False)
    for n in (40, 60, 120, 250):
        d[f"pos{n}"] = d["adj"] / g["adj_high"].transform(lambda s, n=n: s.rolling(n, min_periods=int(n * 0.6)).max())
    for n in (10, 40):
        hi = g["adj_high"].transform(lambda s, n=n: s.rolling(n, min_periods=n // 2).max())
        lo = g["adj_low"].transform(lambda s, n=n: s.rolling(n, min_periods=n // 2).min())
        d[f"range{n}"] = hi / lo - 1
    v = g["volume"]
    v20 = v.transform(lambda s: s.rolling(20, min_periods=10).mean())
    d["vol10_50"] = v.transform(lambda s: s.rolling(10, min_periods=7).mean()) / v.transform(
        lambda s: s.rolling(50, min_periods=30).mean())
    d["v20"] = v20

    base = {
        "price": d["adj"] >= P.min_price,
        "trend": (d["adj"] > d["ema50"]) & (d["ema50"] > d["ema200"]),
        "pos": d["pos_hi"].between(P.near_high_min, P.near_high_max),
        "rsi": d["rsi"].between(P.rsi_low, P.rsi_high),
        "ext": d["ext_ema20"].abs() <= P.max_ext_ema20,
        "vol": d["vol_ratio"] <= P.vol_dryup_max,
        "range": d["range20"] <= P.range_max,
    }
    live = d["liquid"] & (d["date"] >= "2024-08-01")
    mid = d.loc[live, "date"].sort_values().unique()
    mid = mid[len(mid) // 2]
    true = pd.Series(True, index=d.index)

    variants = [
        ("LIVE (all seven as now)", {}),
        ("trend: close > 50-EMA only", {"trend": d["adj"] > d["ema50"]}),
        ("trend: 50-EMA > 200-EMA only", {"trend": d["ema50"] > d["ema200"]}),
        ("trend: off", {"trend": true}),
        ("high window 40 days", {"pos": d["pos40"].between(P.near_high_min, P.near_high_max)}),
        ("high window 60 days", {"pos": d["pos60"].between(P.near_high_min, P.near_high_max)}),
        ("high window 120 days", {"pos": d["pos120"].between(P.near_high_min, P.near_high_max)}),
        ("high window 250 days (52-week)", {"pos": d["pos250"].between(P.near_high_min, P.near_high_max)}),
        ("near high 80-99%", {"pos": d["pos_hi"].between(0.80, 0.99)}),
        ("near high 90-99%", {"pos": d["pos_hi"].between(0.90, 0.99)}),
        ("near high 85-100% (at the high allowed)", {"pos": d["pos_hi"].between(0.85, 1.0)}),
        ("RSI 40-75", {"rsi": d["rsi"].between(40, 75)}),
        ("RSI 50-65", {"rsi": d["rsi"].between(50, 65)}),
        ("RSI off", {"rsi": true}),
        ("20-EMA within 4%", {"ext": d["ext_ema20"].abs() <= 0.04}),
        ("20-EMA within 8%", {"ext": d["ext_ema20"].abs() <= 0.08}),
        ("volume 5d/20d <= 0.8", {"vol": d["vol_ratio"] <= 0.8}),
        ("volume 5d/20d <= 1.2", {"vol": d["vol_ratio"] <= 1.2}),
        ("volume 10d/50d <= 1.0", {"vol": d["vol10_50"] <= 1.0}),
        ("volume off", {"vol": true}),
        ("range 20d <= 10%", {"range": d["range20"] <= 0.10}),
        ("range 20d <= 18%", {"range": d["range20"] <= 0.18}),
        ("range 10d <= 10%", {"range": d["range10"] <= 0.10}),
        ("range 40d <= 20%", {"range": d["range40"] <= 0.20}),
        ("range off", {"range": true}),
        ("volume, range, RSI all off", {"vol": true, "range": true, "rsi": true}),
    ]
    print("Aug 2024 - Nov 2026, excess vs mean liquid stock, next-open entry; [1st half / 2nd half]\n")
    print(f"{'variant':<42} {'coils/day':>9}  " + "  ".join(f"{h}d: n  excess beat [halves]".rjust(36) for h in aa.H))
    for name, over in variants:
        m = live.copy()
        for k, s in {**base, **over}.items():
            m &= s.fillna(False)
        per_day = m.groupby(d["date"]).sum()
        per_day = per_day[per_day.index >= "2024-08-01"].mean()
        cells = "  ".join(f"{n:>6,} {mu:+6.2f}% {bt:3.0f}% [{a:+.2f}/{b:+.2f}]".rjust(36)
                          for n, mu, bt, a, b in (stats(d, m, h, mid) for h in aa.H))
        print(f"{name:<42} {per_day:>9.1f}  {cells}")


if __name__ == "__main__":
    main()
