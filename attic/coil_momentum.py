"""
Coils with strong 12-1 momentum (>= 26%): what separates them further?
Asked 1 Dec 2026. Coil gates as live after the 52-week change. Same ruler
as algo_audit.py (next-open entry, excess over the mean liquid stock,
cooldown = horizon), Aug 2024 onward. Each trait split into thirds within
the strong-momentum coils; CONSISTENT = top-vs-bottom gap has the same sign
in both halves at 40 sessions.

    ~/anaconda3/bin/python attic/algo_audit.py build      # once
    ~/anaconda3/bin/python attic/coil_momentum.py 2>/dev/null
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
MOM_MIN = 0.26

TRAITS = {
    "mom12_1": "12-1 momentum itself",
    "mom20": "last month's return",
    "range20": "20-day range",
    "pos250": "% of 52-week high",
    "coil_days": "sessions in a row as a coil",
    "sector_coils": "other coils in the same sector",
    "rsi": "RSI",
    "vol_ratio": "5d / 20d volume",
    "atr_pct": "daily volatility (ATR %)",
    "ext_ema50": "distance above 50-EMA",
    "cmf": "money flow (CMF)",
    "deliv_quality_rel": "delivery quality vs market",
    "med_turn60": "median turnover (liquidity)",
    "to_trigger": "distance to breakout level",
}


def main() -> None:
    d = aa.forward(pd.read_parquet(aa.FEAT))
    d = d.merge(pd.read_parquet(aa.KLASS), on=["sector", "date"], how="left")
    d = d.sort_values(["symbol", "date"]).reset_index(drop=True)
    g = d.groupby("symbol", sort=False)
    d["pos250"] = d["adj"] / g["adj_high"].transform(lambda s: s.rolling(250, min_periods=150).max())
    d["mom20"] = g["adj"].pct_change(20)
    d["ext_ema50"] = d["adj"] / d["ema50"] - 1
    coil = (d["liquid"] & (d["date"] >= "2024-08-01") & (d["adj"] >= P.min_price)
            & (d["adj"] > d["ema50"]) & (d["ema50"] > d["ema200"])
            & d["pos250"].between(P.near_high_min, P.near_high_max)
            & d["rsi"].between(P.rsi_low, P.rsi_high) & (d["ext_ema20"].abs() <= P.max_ext_ema20)
            & (d["vol_ratio"] <= P.vol_dryup_max) & (d["range20"] <= P.range_max)).fillna(False)
    d["sector_coils"] = d[coil].groupby(["date", "sector"])["symbol"].transform("size") - 1
    strong = coil & (d["mom12_1"] >= MOM_MIN)
    mid = d.loc[coil, "date"].sort_values().unique()
    mid = mid[len(mid) // 2]

    def line(lab, m):
        cells = "  ".join(f"{h}d n={n:>5,} {mu:+6.2f}% beat {bt:3.0f}% [{a:+.2f}/{b:+.2f}]"
                          for h, (n, mu, bt, a, b) in zip(aa.H, (stats(d, m, hh, mid) for hh in aa.H)))
        print(f"{lab:<44} {cells}")
        return [stats(d, m, hh, mid) for hh in aa.H]

    line("all coils (52-week rule)", coil)
    line("strong momentum coils", strong)
    agree = d["klass"].isin(["CROSSING", "PULLBACK", "CROSSING_UNVERIFIED"])
    line("  + sector agrees", strong & agree)
    line("  + sector disqualified", strong & (d["klass"] == "DISQUALIFIED"))
    print()
    for col, lab in TRAITS.items():
        v = d.loc[strong, col]
        if v.notna().sum() < 300:
            continue
        q = v.quantile([1 / 3, 2 / 3]).values
        res = {}
        for name, sel in [("low", v <= q[0]), ("mid", (v > q[0]) & (v <= q[1])), ("high", v > q[1])]:
            m = pd.Series(False, index=d.index)
            m.loc[sel[sel].index] = True
            res[name] = line(f"{lab if name == 'low' else '':<26} {name:<4} {v[sel].min():>6.3g}..{v[sel].max():<6.3g}", m)
        hi, lo = res["high"][1], res["low"][1]
        same = np.sign(hi[3] - lo[3]) == np.sign(hi[4] - lo[4])
        print(f"{'':<26} high - low at 40d {hi[1] - lo[1]:+.2f}%  halves {hi[3] - lo[3]:+.2f} / "
              f"{hi[4] - lo[4]:+.2f}{'  CONSISTENT' if same else ''}\n")


if __name__ == "__main__":
    main()
