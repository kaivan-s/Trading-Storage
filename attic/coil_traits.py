"""
Coils: which visible traits separate the coils that went on to beat the
market from the ones that did not? Asked 1 Dec 2026 ("I sort by Tightness and
know that is not right").

Same ruler as algo_audit.py: entry at the next open, excess return over the
mean liquid stock at 20 and 40 sessions, one signal per symbol per horizon.
Each trait is split into thirds across all coil days; a trait earns a place
only if the top and bottom thirds differ the same way in both halves.

    ~/anaconda3/bin/python attic/algo_audit.py build      # once, ~2 min
    ~/anaconda3/bin/python attic/coil_traits.py 2>/dev/null
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import algo_audit as aa  # noqa: E402

aa.H = (20, 40)
HS = (20, 40)

TRAITS = {
    "coil_score": "Tightness score",
    "to_trigger": "distance to breakout level",
    "coil_days": "sessions in a row as a coil",
    "base_days": "days near the high (of 60)",
    "pos_hi": "% of the coil-window high",
    "hi250": "% of 250-day high",
    "rsi": "RSI",
    "vol_ratio": "5d / 20d volume",
    "range20": "20-day range",
    "contraction": "range vs 20 sessions ago",
    "cmf": "money flow (CMF)",
    "deliv_quality_rel": "delivery quality vs market",
    "atr_pct": "daily volatility (ATR %)",
    "ext_ema20": "distance from 20-EMA",
    "mom12_1": "12-1 month momentum",
    "med_turn60": "median turnover (liquidity)",
    "sector_coils": "other coils in the same sector",
}


def stats(d: pd.DataFrame, mask: pd.Series, h: int, mid) -> tuple:
    m = aa.cooldown(d, mask & d[f"x{h}"].notna(), h)
    x = d.loc[m, f"x{h}"] * 100
    a, b = x[d.loc[m, "date"] < mid], x[d.loc[m, "date"] >= mid]
    return len(x), x.mean(), (x > 0).mean() * 100, a.mean(), b.mean()


def main() -> None:
    d = aa.forward(pd.read_parquet(aa.FEAT))
    d = aa.gates(d)
    d = d.merge(pd.read_parquet(aa.KLASS), on=["sector", "date"], how="left")
    d = d.sort_values(["symbol", "date"]).reset_index(drop=True)
    g = d.groupby("symbol", sort=False)
    d["hi250"] = d["adj"] / g["adj_high"].transform(lambda s: s.rolling(250, min_periods=150).max())
    sc_ = pd.DataFrame({
        "s_vol": aa.stk._norm(d["vol_ratio"], 0.40, 1.00, invert=True),
        "s_range": aa.stk._norm(d["range20"], 0.04, aa.P.range_max, invert=True),
        "s_contract": aa.stk._norm(d["contraction"].fillna(1.0), 0.4, 1.2, invert=True),
        "s_cmf": aa.stk._norm(d["cmf"].fillna(0.0), -0.05, 0.20),
        "s_deliv": aa.stk._norm(d["deliv_quality_rel"].fillna(1.0), 0.85, 1.40),
        "s_base": aa.stk._norm(d["base_days"].fillna(0), 25, 55),
    })
    d["coil_score"] = sc_.mean(axis=1) * 100
    coil = d["coil_hit"] & (d["date"] >= "2024-08-01")
    d["sector_coils"] = d[coil].groupby(["date", "sector"])["symbol"].transform("size") - 1
    mid = d.loc[coil, "date"].sort_values().unique()
    mid = mid[len(mid) // 2]

    print(f"coil days {int(coil.sum()):,}, {d.loc[coil,'date'].min():%b %Y} - {d.loc[coil,'date'].max():%b %Y}; "
          "excess return vs mean liquid stock, next-open entry\n")
    for h in HS:
        n, mu, beat, a, b = stats(d, coil, h, mid)
        print(f"all coils {h}d: n={n:,} {mu:+.2f}% beat {beat:.0f}% [{a:+.2f} / {b:+.2f}]")
    setup = d["klass"].isin(["CROSSING", "PULLBACK", "CROSSING_UNVERIFIED"])
    for lab, m in [("sector agrees", coil & setup), ("sector disqualified", coil & (d["klass"] == "DISQUALIFIED"))]:
        for h in HS:
            n, mu, beat, a, b = stats(d, m, h, mid)
            print(f"  {lab:<20} {h}d: n={n:,} {mu:+.2f}% beat {beat:.0f}% [{a:+.2f} / {b:+.2f}]")
    print()

    hdr = f"{'trait':<34} {'third':<6} {'range':<17} " + "  ".join(f"{h}d: n  excess beat [halves]".rjust(36) for h in HS)
    print(hdr)
    for col, lab in TRAITS.items():
        v = d.loc[coil, col]
        if v.notna().sum() < 300:
            continue
        q = v.quantile([1 / 3, 2 / 3]).values
        cuts = [("low", v <= q[0]), ("mid", (v > q[0]) & (v <= q[1])), ("high", v > q[1])]
        res = {}
        for name, sel in cuts:
            m = pd.Series(False, index=d.index)
            m.loc[sel[sel].index] = True
            lo, hi = v[sel].min(), v[sel].max()
            row = [stats(d, m, h, mid) for h in HS]
            res[name] = row
            cells = "  ".join(f"{n:>5,} {mu:+6.2f}% {bt:3.0f}% [{a:+.2f}/{b:+.2f}]".rjust(36) for n, mu, bt, a, b in row)
            print(f"{lab if name == 'low' else '':<34} {name:<6} {lo:>7.3g}..{hi:<8.3g} {cells}")
        hi40, lo40 = res["high"][1], res["low"][1]
        same = np.sign(hi40[3] - lo40[3]) == np.sign(hi40[4] - lo40[4])
        print(f"{'':<34} high - low at 40d: {hi40[1] - lo40[1]:+.2f}%"
              f"  halves {hi40[3] - lo40[3]:+.2f} / {hi40[4] - lo40[4]:+.2f}{'  CONSISTENT' if same else ''}\n")


if __name__ == "__main__":
    main()
