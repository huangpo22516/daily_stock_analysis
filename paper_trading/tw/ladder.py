"""回撤階梯每日判定（2026-12-18 新增，取代手動計算；凍結期內只修 bug、不改規則）。

用法：python ladder.py [YYYY-MM-DD]   → 印出當日判定，並寫入 research/ladder_log.csv（同一天覆寫）
資料：FinMind TAIEX 日線（完整、不缺日）；失敗才用 Yahoo ^TWII。
規則（PLAYBOOK「回撤階梯」）：回撤 = 收盤 / 近 252 日最高收盤 − 1
  > -10% → 70%；≤ -10% → 40%；≤ -20% → 20%（快砍，當天成立）；
  已在較低階時，收盤 ≥ 60 日線且回撤已回到上一階範圍，才升一階（慢回）。
"""
import csv
import os
import sys
from datetime import date, timedelta

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(HERE, "research", "ladder_log.csv")


def taiex_series(end: str):
    start = (date.fromisoformat(end) - timedelta(days=420)).isoformat()
    try:
        d = requests.get("https://api.finmindtrade.com/api/v4/data",
                         params=dict(dataset="TaiwanStockPrice", data_id="TAIEX", start_date=start, end_date=end),
                         timeout=60).json().get("data", [])
        if len(d) > 260:
            return [(r["date"], float(r["close"])) for r in d]
    except Exception:  # noqa: BLE001
        pass
    import yfinance as yf
    h = yf.Ticker("^TWII").history(start=start, end=(date.fromisoformat(end) + timedelta(days=1)).isoformat())
    return [(i.strftime("%Y-%m-%d"), float(c)) for i, c in h["Close"].items()]


def level_for_dd(dd):
    return 70 if dd > -0.10 else (40 if dd > -0.20 else 20)


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else date.today().isoformat()
    s = [x for x in taiex_series(d) if x[0] <= d]
    if not s or s[-1][0] != d:
        sys.exit(f"{d} 沒有加權資料（休市或資料未更新）")
    closes = [c for _, c in s]
    c = closes[-1]
    peak = max(closes[-252:])
    ma60 = sum(closes[-60:]) / 60
    dd = c / peak - 1
    prev = None
    if os.path.exists(LOG):
        rows = [r for r in csv.DictReader(open(LOG, encoding="utf-8")) if r["date"] < d]
        if rows:
            prev = int(rows[-1]["level"])
    raw = level_for_dd(dd)
    if prev is None or raw <= prev:
        level = raw  # 快砍（或首次）
    else:  # 慢回：一次只升一階，且需站上 60 日線
        up = {20: 40, 40: 70}[prev]
        level = up if (c >= ma60 and raw >= up) else prev
    rows = []
    if os.path.exists(LOG):
        rows = [r for r in csv.DictReader(open(LOG, encoding="utf-8")) if r["date"] != d]
    rows.append(dict(date=d, close=f"{c:.2f}", peak252=f"{peak:.2f}", dd=f"{dd:.4f}", ma60=f"{ma60:.2f}", level=level))
    rows.sort(key=lambda r: r["date"])
    with open(LOG, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"{d} 加權 {c:,.2f}｜252 日高 {peak:,.2f}｜回撤 {dd:.2%}｜60 日線 {ma60:,.2f}｜目標 {level}%"
          + (f"（前一日 {prev}%）" if prev is not None else ""))


if __name__ == "__main__":
    main()
