"""每日把量化篩選前 3 名（股票、未排除）機械記成影子部位（2026-12-04 週檢討採納）。

用法：python quant/auto_shadow.py YYYYMMDD 下一交易日YYYY-MM-DD
- 進場價＝收盤 × 1.03（等於「次日開盤就買」，除非跳空 > 3%）；停損取篩選的 stop，目標放寬到 +25%（實質是 20 日持有）。
- 固定 28 個日曆日後到期（約 4 週；遇休市實際交易日會少於 20 天，12/31 週檢討更正說明，所有影子一致適用）；到期以收盤出場計 R 與扣成本對加權超額。
- 同一檔若已有未結束的「量化前三」影子就略過，避免重複。
評分：滿 20 筆且平均超額 > 0，衛星才開始小部位實單（每筆風險 0.5%、最多 2 檔）。
"""
import json
import os
import subprocess
import sys
from datetime import date, timedelta

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TW = os.path.dirname(HERE)


def tick_round(p):
    for lim, t in ((10, 0.01), (50, 0.05), (100, 0.1), (500, 0.5), (1000, 1.0)):
        if p < lim:
            return round(round(p / t) * t, 2)
    return round(round(p / 5) * 5, 2)


def main():
    target, nxt = sys.argv[1], sys.argv[2]
    d = pd.read_csv(os.path.join(HERE, f"screen_{target}.csv"), dtype={"code": str})
    top = d[(d.kind == "stock") & (d.excluded.isna())].sort_values("score", ascending=False).head(3)
    led = json.load(open(os.path.join(TW, "ledger.json"), encoding="utf-8"))
    live = {s["code"] for s in led.get("shadow", []) if s.get("strategy") == "量化前三" and s["status"] in ("WAIT", "OPEN")}
    expire = (date.fromisoformat(nxt) + timedelta(days=28)).isoformat()
    for _, r in top.iterrows():
        if r.code in live:
            print(f"略過 {r.code}（已有未結束的量化前三影子）")
            continue
        entry, stop, tgt = tick_round(r.close * 1.03), tick_round(r.stop), tick_round(r.close * 1.25)  # 目標放寬到 +25%：實質是 20 日持有、只用停損保護，量的是期間超額
        # 12/23 修正：篩選的停損以「拉回進場區」為基準；股價遠離進場區時（例如 20 日 +43%），停損會掉到 -30%，
        # 但機械影子是以收盤附近進場，所以停損改以收盤為基準、套用篩選本身的 -9% 下限。
        if stop < r.close * 0.85:
            stop = tick_round(r.close * 0.91)
        if not (stop < r.close < tgt):
            print(f"略過 {r.code}（停損／目標不合理）")
            continue
        p0 = (r.close - stop) / (tgt - stop)
        subprocess.run([sys.executable, os.path.join(TW, "engine.py"), "shadow", r.code, "--entry", str(entry),
                        "--stop", str(stop), "--target", str(tgt), "--strategy", "量化前三",
                        "--prob", f"{p0:.2f}", "--expire", expire, "--date", nxt,
                        "--note", f"{target} 量化前三機械影子（score {r.score:.1f}）；prob 取 p0，不做主觀判斷"],
                       check=True)


if __name__ == "__main__":
    main()
