"""
Download NSE bulk and block deals (Oct 2023 onward) into
data/cache/deals_hist/{bulk,block}_YYYYMM.csv. The JSON endpoint caps at 70
rows per request; the csv=true variant returns the full list.

Run: /usr/local/bin/python3.11 attic/deals_hist.py   (needs network)
"""
from __future__ import annotations

import io
import os
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fetch import BASE, NSESession  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "cache", "deals_hist")
URL = BASE + "/api/historicalOR/bulk-block-short-deals?optionType={kind}_deals&from={a}&to={b}&csv=true"
REF = BASE + "/report-detail/display-bulk-and-block-deals"


def load() -> pd.DataFrame:
    """All saved deals: date, symbol, client, side, qty, price, kind."""
    frames = []
    for f in sorted(os.listdir(OUT)):
        d = pd.read_csv(os.path.join(OUT, f))
        d.columns = [c.strip().lstrip("\ufeff") for c in d.columns]
        frames.append(pd.DataFrame({
            "date": pd.to_datetime(d["Date"], format="%d-%b-%Y"),
            "symbol": d["Symbol"].str.strip(),
            "client": d["Client Name"].str.strip(),
            "side": d["Buy / Sell"].str.strip().str.upper(),
            "qty": pd.to_numeric(d["Quantity Traded"].astype(str).str.replace(",", ""), errors="coerce"),
            "price": pd.to_numeric(d["Trade Price / Wght. Avg. Price"].astype(str).str.replace(",", ""), errors="coerce"),
            "kind": f.split("_")[0],
        }))
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    s = NSESession()
    today = pd.Timestamp.today().normalize()
    for start in pd.date_range("2023-10-01", today, freq="MS"):
        end = min(start + pd.offsets.MonthEnd(0), today)
        for kind in ("bulk", "block"):
            path = os.path.join(OUT, f"{kind}_{start:%Y%m}.csv")
            if os.path.exists(path) and end < today - pd.Timedelta(days=3):
                continue
            url = URL.format(kind=kind, a=f"{start:%d-%m-%Y}", b=f"{end:%d-%m-%Y}")
            for attempt in range(3):
                try:
                    r = s.s.get(url, headers={"Referer": REF}, timeout=60)
                    r.raise_for_status()
                    text = r.content.decode("utf-8-sig")
                    pd.read_csv(io.StringIO(text))
                    open(path, "w").write(text)
                    print(f"{kind} {start:%Y-%m}: {text.count(chr(10)) - 1} rows")
                    break
                except Exception as exc:
                    print(f"{kind} {start:%Y-%m}: retry ({exc})")
                    time.sleep(3)
            time.sleep(1)


if __name__ == "__main__":
    main()
