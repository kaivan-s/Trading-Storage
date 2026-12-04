"""
Is there a multi-day "likely to fall" list? Asked 2 Dec 2026 as an
alternative (or companion) to Gap-Ups in Downtrends, which is an intraday fade.

Same ruler as algo_audit.py, short side: entry at the next open, the score is
the market's excess return minus the stock's (positive = the stock lagged),
cooldown = horizon, PASS = above 0.25% in both halves. Also reports how often
the stock fell outright and the share that rose 10%+ (the short's squeeze tail).

F&O = any symbol in the cached F&O bhavcopies (Jun 2025 - Oct 2026). In the
cash market a short can't be held overnight, so only those names are
holdable as multi-day shorts.

    ~/anaconda3/bin/python attic/algo_audit.py build      # once
    ~/anaconda3/bin/python attic/fall_list.py 2>/dev/null
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import algo_audit as aa  # noqa: E402

aa.H = (5, 10, 20)
FO_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "fo"


def fo_symbols() -> set[str]:
    syms: set[str] = set()
    for f in sorted(FO_DIR.glob("fo_*.csv.gz"))[::20]:
        x = pd.read_csv(f, usecols=["symbol", "fut_oi"])
        syms |= set(x.loc[x["fut_oi"] > 0, "symbol"])
    return syms


def line(d, lab, m):
    mid = d.loc[m, "date"].sort_values().unique()
    if len(mid) == 0:
        return
    cells = []
    for h in aa.H:
        k = aa.cooldown(d, m & d[f"x{h}"].notna(), h)
        x = -d.loc[k, f"x{h}"] * 100
        f = d.loc[k, f"f{h}"] * 100
        half = d.loc[k, "date"] < MID
        a, b = x[half].mean(), x[~half].mean()
        ok = a > aa.COST and b > aa.COST
        cells.append(f"{h:>2}d n={len(x):>6,} lag {x.mean():+5.2f}% [{a:+.2f}/{b:+.2f}]"
                     f" fell {100 * (f < 0).mean():3.0f}% up10+ {100 * (f > 10).mean():3.0f}%{' PASS' if ok else ''}")
    print(f"{lab:<40}" + " | ".join(cells))


def main() -> None:
    global MID
    d = aa.forward(pd.read_parquet(aa.FEAT))
    d = d.sort_values(["symbol", "date"]).reset_index(drop=True)
    MID = np.sort(d["date"].unique())[len(d["date"].unique()) // 2]
    g = d.groupby("symbol", sort=False)
    low250 = g["adj_low"].transform(lambda s: s.rolling(250, min_periods=150).min())
    high250 = g["adj_high"].transform(lambda s: s.rolling(250, min_periods=150).max())
    d["pos_lo"] = d["adj"] / low250
    d["pos250"] = d["adj"] / high250
    d["ret5"] = d["adj"] / g["adj"].shift(5) - 1
    d["day"] = d["adj"] / g["adj"].shift(1) - 1
    d["vday"] = d["volume"] / g["volume"].transform(lambda s: s.shift(1).rolling(20, min_periods=10).median())
    d["mom_rank"] = d[d["liquid"]].groupby("date")["mom12_1"].rank(pct=True)
    d["vol_rank"] = d[d["liquid"]].groupby("date")["atr_pct"].rank(pct=True)
    fo = d["symbol"].isin(fo_symbols())

    down = (d["adj"] < d["ema50"]) & (d["ema50"] < d["ema200"])
    rules = {
        "downtrend (close<50<200 EMA)": down,
        "12-1 momentum bottom 10%": d["mom_rank"] <= 0.10,
        "downtrend + momentum bottom 10%": down & (d["mom_rank"] <= 0.10),
        "bear coil (mirror of coils)": down & d["pos_lo"].between(1.01, 1.15) & d["rsi"].between(32, 55)
            & (d["ext_ema20"].abs() <= 0.06) & (d["vol_ratio"] <= 1.0) & (d["range20"] <= 0.14),
        "new 52w low on 2x volume": (d["adj"] <= low250 * 1.0001) & (d["vday"] >= 2),
        "bear rally to 50-EMA, RSI 50-62": (d["ema50"] < d["ema200"]) & (d["adj"] < d["ema200"])
            & (d["adj"] / d["ema50"]).between(0.97, 1.02) & d["rsi"].between(50, 62),
        "fell 10%+ on 3x volume, in downtrend": d["day"].between(-0.35, -0.10) & (d["vday"] >= 3)
            & (g["ema50"].shift(1) < g["ema200"].shift(1)),
        "fell 10%+ on 3x volume, any trend": d["day"].between(-0.35, -0.10) & (d["vday"] >= 3),
        "dead-cat: +20% in 5d inside downtrend": (d["ret5"] >= 0.20) & (d["ema50"] < d["ema200"]),
        "most volatile 10% (ATR%)": d["vol_rank"] >= 0.90,
        "money flow out (CMF<=-0.2) + downtrend": (d["cmf"] <= -0.2) & down,
        "far below 52w high (<50%) + downtrend": (d["pos250"] < 0.5) & down,
    }
    for uni, base in [("ALL LIQUID", d["liquid"]), ("F&O ONLY, vs the mean F&O stock", d["liquid"] & fo)]:
        if uni.startswith("F&O"):
            for h in aa.H:
                bench = d[base].groupby("date")[f"f{h}"].mean()
                d[f"x{h}"] = d[f"f{h}"] - d["date"].map(bench)
        print(f"== {uni}  (lag = market minus stock, next-open entry; [1st/2nd half])")
        line(d, "every stock", base)
        for lab, m in rules.items():
            line(d, lab, base & m.fillna(False))
        print()


if __name__ == "__main__":
    main()
