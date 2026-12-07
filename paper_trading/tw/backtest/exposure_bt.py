"""使用者要求「提高報酬、但下跌時勇於砍部位」：比較固定比例 vs 慢速趨勢濾網 vs 回撤階梯（2026-12-07）。
沿用 regime_bt.py 的資料、成交與成本模型（t 日收盤決定、t+1 開盤 0050 成交；來回 0.585%）。
訓練期 2015–2021 選參，樣本外 2022–2026-12。"""
import numpy as np
import pandas as pd
import regime_bt as R

d = R.load()
IS, OOS = ("2015-01-01", "2021-12-31"), ("2022-01-01", "2026-12-31")
d["ma200"] = d.c.rolling(200).mean()
d["peak"] = d.c.rolling(252, min_periods=60).max()
d["dd"] = d.c / d.peak - 1
month_end = pd.Series(d.index.month, index=d.index) != pd.Series(d.index.month, index=d.index).shift(-1)


def ma200_monthly(hi, lo):
    """月底檢查：加權 ≥ 200 日線用 hi，否則 lo；其餘日子維持。"""
    t = pd.Series(np.nan, index=d.index)
    cur = hi
    for i, dt in enumerate(d.index):
        if month_end.iloc[i] and not np.isnan(d.ma200.iloc[i]):
            cur = hi if d.c.iloc[i] >= d.ma200.iloc[i] else lo
        t.iloc[i] = cur
    return t


def dd_ladder(base, steps, reentry="ma60"):
    """回撤階梯：加權距 252 日高點回撤達門檻就『當天收盤決定、隔天』砍到對應水位（快砍）；
    收盤站回 60 日線才往上恢復一階（慢回），避免反覆進出。steps=[(-0.10,0.35),(-0.20,0.15)]"""
    t = pd.Series(np.nan, index=d.index)
    lvl = 0  # 0=base, k=steps[k-1]
    levels = [base] + [w for _, w in steps]
    for i in range(len(d)):
        dd, c, m = d.dd.iloc[i], d.c.iloc[i], d[reentry].iloc[i]
        if np.isnan(dd):
            t.iloc[i] = base; continue
        deep = 0
        for k, (th, _) in enumerate(steps, 1):
            if dd <= th:
                deep = k
        if deep > lvl:
            lvl = deep
        elif lvl > 0 and not np.isnan(m) and c >= m and deep < lvl:
            lvl -= 1
        t.iloc[i] = levels[lvl]
    return t


strats = {}
for w in (0.3, 0.5, 0.7, 1.0):
    strats[f"固定 {int(w*100)}%"] = R.fixed(d, w)
for hi, lo in ((0.7, 0.3), (1.0, 0.3), (0.7, 0.1), (1.0, 0.5)):
    strats[f"200日線月檢 {int(hi*100)}/{int(lo*100)}"] = R.simulate(d, ma200_monthly(hi, lo), half=False)
for base, steps in ((0.7, [(-0.10, 0.4), (-0.20, 0.2)]), (0.7, [(-0.08, 0.4), (-0.15, 0.2)]),
                    (1.0, [(-0.10, 0.5), (-0.20, 0.25)]), (0.6, [(-0.10, 0.35), (-0.20, 0.15)])):
    name = f"回撤階梯 {int(base*100)}%→" + "→".join(f"{int(w*100)}%@{int(-th*100)}%" for th, w in steps)
    strats[name] = R.simulate(d, dd_ladder(base, steps), half=False)

rows = []
for k, s in strats.items():
    for lab, (a, b) in (("訓練", IS), ("樣本外", OOS)):
        m = R.metrics(s, a, b)
        rows.append({"策略": k, "期間": lab, **{x: m[x] for x in ("年化報酬", "最大回撤", "Sharpe", "Calmar", "平均曝險", "成本拖累/年")}})
df = pd.DataFrame(rows)
pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 40)
for lab in ("訓練", "樣本外"):
    x = df[df.期間 == lab].drop(columns="期間").set_index("策略")
    fmt = x.copy()
    for c in ("年化報酬", "最大回撤", "平均曝險", "成本拖累/年"):
        fmt[c] = (x[c] * 100).map(lambda v: f"{v:6.2f}%")
    for c in ("Sharpe", "Calmar"):
        fmt[c] = x[c].map(lambda v: f"{v:5.2f}")
    print(f"\n=== {lab} ===\n{fmt.to_string()}")
df.to_csv("output/exposure_compare.csv", index=False)
