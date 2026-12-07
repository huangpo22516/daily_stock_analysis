#!/usr/bin/env python3
"""Regime → 大盤 ETF 核心水位規則回測（含基準、候選改法、因子相關矩陣）。

前置（快取在 data/regime/，已存在即跳過；--fetch 強制重抓）：
  - FinMind TaiwanStockTotalInstitutionalInvestors（全市場三大法人，不帶 data_id，一次請求）
  - FinMind TaiwanStockPrice data_id=TAIEX（加權指數 OHLC + 成交金額，一次請求）
  - Yahoo 0050.TW 含息還原 OHLC（auto_adjust=True）
  - Yahoo 211 檔個股還原 OHLC（因子 ATR%／距 20 日高點用）
執行：python regime_bt.py
輸出：output/regime_*.csv、output/regime_tables.md、output/factor_corr*.csv

時間軸：t 日收盤後判定 Regime/目標水位，t+1 開盤以 0050 還原開盤價成交。
成本：買 0.1425% + 滑價 0.1%；賣 0.1425% + 證交稅 0.1% + 滑價 0.1%（來回 0.585%）。
現金報酬 0。持有比重隨價格漂移；每月第一個交易日若偏離目標 > 2pp 才再平衡（所有策略同規則）。
"""
import json
import os
import sys
import urllib.request

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RD = os.path.join(HERE, "data", "regime")
OUT = os.path.join(HERE, "output")
API = "https://api.finmindtrade.com/api/v4/data"
FETCH_START, FETCH_END = "2014-10-01", "2026-12-07"
START = pd.Timestamp("2015-01-01")
IS_END = pd.Timestamp("2021-12-31")
OOS_START = pd.Timestamp("2022-01-01")
BUY_COST = 0.001425 + 0.001
SELL_COST = 0.001425 + 0.001 + 0.001
REBAL_BAND = 0.02
TARGET = {3: 0.50, 2: 0.30, 1: 0.15, 0: 0.10}
NAMES = {3: "偏多", 2: "中性", 1: "觀察轉折", 0: "Risk-off"}
SEED = 20261207


# ============================================================ data
def _finmind(params, path, force):
    if os.path.exists(path) and not force:
        return pd.read_csv(path)
    url = API + "?" + "&".join(f"{k}={v}" for k, v in params.items())
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 backtest"})
    with urllib.request.urlopen(req, timeout=180) as r:
        d = json.loads(r.read().decode("utf-8"))
    if d.get("status") != 200:
        raise RuntimeError(d.get("msg"))
    df = pd.DataFrame(d["data"])
    df.to_csv(path, index=False, compression="gzip")
    return df


def _yahoo(force):
    import yfinance as yf
    p = os.path.join(RD, "0050_adj.csv.gz")
    if force or not os.path.exists(p):
        df = yf.download("0050.TW", start="2014-06-01", end="2026-12-08", auto_adjust=True, progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
        df.to_csv(p)
    if force or not os.path.exists(os.path.join(RD, "stk_close.csv.gz")):
        codes = pd.read_csv(os.path.join(HERE, "universe.csv"), dtype={"code": str}).code.tolist()
        tick = [c + ".TW" for c in codes]
        fr = {k: [] for k in ["Open", "High", "Low", "Close", "Volume"]}
        for i in range(0, len(tick), 50):
            b = tick[i:i + 50]
            df = yf.download(b, start="2014-06-01", end="2026-12-08", auto_adjust=True,
                             group_by="ticker", threads=True, progress=False)
            for t in b:
                if t in df.columns.get_level_values(0):
                    for k in fr:
                        fr[k].append(df[t][k].rename(t[:-3]))
        for k, lst in fr.items():
            w = pd.concat(lst, axis=1).sort_index()
            w.index = pd.to_datetime(w.index).tz_localize(None).normalize()
            w.to_csv(os.path.join(RD, f"stk_{k.lower()}.csv.gz"))


def load(force=False):
    os.makedirs(RD, exist_ok=True)
    inst = _finmind({"dataset": "TaiwanStockTotalInstitutionalInvestors", "start_date": FETCH_START,
                     "end_date": FETCH_END}, os.path.join(RD, "total_inst.csv.gz"), force)
    tx = _finmind({"dataset": "TaiwanStockPrice", "data_id": "TAIEX", "start_date": FETCH_START,
                   "end_date": FETCH_END}, os.path.join(RD, "taiex_finmind.csv.gz"), force)
    _yahoo(force)

    tx["date"] = pd.to_datetime(tx["date"])
    d = tx.set_index("date")[["open", "max", "min", "close", "Trading_money"]]
    d.columns = ["o", "h", "l", "c", "money"]
    inst["date"] = pd.to_datetime(inst["date"])
    inst["net"] = inst["buy"] - inst["sell"]
    pv = inst.pivot_table(index="date", columns="name", values="net", aggfunc="sum")
    d["fnet"] = (pv["Foreign_Investor"].fillna(0) + pv.get("Foreign_Dealer_Self", 0).fillna(0)).reindex(d.index)

    e = pd.read_csv(os.path.join(RD, "0050_adj.csv.gz"), index_col=0, parse_dates=True)
    e = e.reindex(d.index)
    d["etf_c"] = e["Close"].ffill()
    d["etf_o"] = e["Open"].where(e["Open"].notna() & (e["Volume"] > 0), d["etf_c"].shift())  # 缺資料=無法交易，以前收代替

    # 指標
    d["ma20"] = d.c.rolling(20).mean()
    d["ma60"] = d.c.rolling(60).mean()
    tr = pd.concat([d.h - d.l, (d.h - d.c.shift()).abs(), (d.l - d.c.shift()).abs()], axis=1).max(axis=1)
    d["atr14"] = tr.rolling(14).mean()
    d["f5"] = d.fnet.rolling(5).sum()
    d["f10"] = d.fnet.rolling(10).sum()
    d["ratio"] = d.fnet / d.money

    sc = pd.read_csv(os.path.join(RD, "stk_close.csv.gz"), index_col=0, parse_dates=True).reindex(d.index)
    ma = sc.rolling(20, min_periods=20).mean()
    valid = ma.notna() & sc.notna()
    d["breadth"] = ((sc > ma) & valid).sum(axis=1) / valid.sum(axis=1).where(valid.sum(axis=1) >= 50)
    return d


# ============================================================ regime engine
def flow_series(d, fx):
    """回傳 (中性用外資訊號, 偏多用外資訊號)，>0 視為淨買超。"""
    kind = fx[0]
    if kind == "sum":
        return d.f5.values, d.f10.values
    n = fx[1]
    base = d.fnet if kind == "ema" else d.ratio
    return (base.ewm(span=n, adjust=False).mean().values,
            base.ewm(span=2 * n, adjust=False).mean().values)


def regime_targets(d, cfg):
    """依 cfg 逐日判定 Regime；回傳 DataFrame(level, target, forced)。"""
    fx = cfg.get("fx", ("sum",))
    buf = cfg.get("buf", ("pct", 0.01))
    breadth = cfg.get("breadth")
    ex = cfg.get("exit", ("riskoff_low",))
    simple = cfg.get("simple")

    c, l = d.c.values, d.l.values
    ma = {20: d.ma20.values, 60: d.ma60.values}
    atr = d.atr14.values
    br = d.breadth.values
    fl5, fl10 = flow_series(d, fx)
    n = len(d)
    lowN = pd.Series(c).rolling(ex[1]).min().shift().values if ex[0] == "lowN" else None
    high20 = pd.Series(c).rolling(20).max().shift().values

    def ub(k, t):  # 升級門檻的緩衝（點數）
        if buf[0] == "pct":
            return buf[1] * ma[k][t]
        if buf[0] == "atr":
            return buf[1] * atr[t]
        return 0.0

    def above_up(k, t):
        if buf[0] == "confirm":
            return t >= 1 and c[t] >= ma[k][t] and c[t - 1] >= ma[k][t - 1]
        return c[t] >= ma[k][t] + ub(k, t)

    def above_stay(k, t):
        if buf[0] == "confirm":
            return not (t >= 1 and c[t] < ma[k][t] and c[t - 1] < ma[k][t - 1])
        return c[t] >= ma[k][t] - ub(k, t)

    def flow_ok(L, t):
        if L == 3:
            return fl10[t] > 0
        if L == 2:
            return fl5[t] > 0
        return True

    def price_up(L, t):
        return above_up(60, t) if L == 3 else (above_up(20, t) if L >= 1 else True)

    def price_stay(L, t):
        return above_stay(60, t) if L == 3 else (above_stay(20, t) if L >= 1 else True)

    lv = np.zeros(n, int)
    tg = np.zeros(n)
    forced = np.zeros(n, bool)
    cur, cnt, stop, flag, peak = 0, 0, np.nan, False, np.nan
    started = False
    for t in range(n):
        if np.isnan(ma[60][t]) or np.isnan(fl10[t]) or np.isnan(atr[t]):
            lv[t], tg[t] = 0, np.nan
            continue
        if simple is not None:  # 參考用簡單規則：≥60 日線 → hi，否則 lo
            on = c[t] >= ma[60][t]
            tg[t] = simple[0] if on else simple[1]
            lv[t] = 3 if on else 0
            continue
        prev = cur
        if not started:  # 初始化：用無方向限制的判定
            cur = next((L for L in (3, 2, 1) if price_stay(L, t) and flow_ok(L, t)), 0)
            started = True
            prev = -1
        else:
            up = next((L for L in (3, 2, 1) if price_up(L, t) and flow_ok(L, t)), 0)
            if breadth is not None and not (br[t] >= breadth):
                up = -1  # 廣度不足：不允許升級
            if up > cur:
                cur, cnt = up, 0
            else:
                p_ok, f_ok = price_stay(cur, t), flow_ok(cur, t)
                land = next((L for L in range(cur - 1, 0, -1) if price_stay(L, t) and flow_ok(L, t)), 0)
                if p_ok and f_ok:
                    cnt = 0
                elif not p_ok:
                    cur, cnt = land, 0
                else:  # 只因外資轉負
                    cnt += 1
                    if cnt >= 2:
                        cur, cnt = land, 0
        upgraded = cur > prev and prev >= 0
        # ---- 強制出場
        if ex[0] == "riskoff_low":
            # 主版本：Risk-off 決策點（轉入 Risk-off 當日）的加權收盤為出場線（PLAYBOOK 的 38,195
            # 即 11/25 收盤）；只在 Risk-off 期間有效，收盤跌破即歸 0 並鎖定，直到 Regime 升級離開 Risk-off。
            if cur == 0 and prev != 0:
                stop, flag = c[t], False
            if cur != 0:
                flag = False
            elif not flag and c[t] < stop:
                flag = True
        elif ex[0] == "riskoff_intraday":
            if cur == 0 and prev != 0:
                stop, flag = l[t], False
            if cur != 0:
                flag = False
            elif not flag and c[t] < stop:
                flag = True
        elif ex[0] == "riskoff_low_literal":
            # 字面版本：出場線沿用到下一次 Risk-off，任何 Regime 下收盤低於線即 0，回到線上即恢復。
            if cur == 0 and prev != 0:
                stop = c[t]
            flag = (not np.isnan(stop)) and c[t] < stop
        elif ex[0] in ("lowN", "atr"):
            if np.isnan(peak):
                peak = c[t]
            if flag and (upgraded or (not np.isnan(high20[t]) and c[t] >= high20[t])):
                flag, peak = False, c[t]  # 重新進場：Regime 升級或收盤創 20 日新高
            if not flag:
                peak = max(peak, c[t])
                if ex[0] == "lowN" and not np.isnan(lowN[t]) and c[t] < lowN[t]:
                    flag = True
                if ex[0] == "atr" and c[t] < peak - ex[1] * atr[t]:
                    flag = True
        else:
            flag = False
        lv[t] = cur
        forced[t] = flag
        tg[t] = 0.0 if flag else TARGET[cur]
    return pd.DataFrame({"level": lv, "target": tg, "forced": forced}, index=d.index)


# ============================================================ simulator
def simulate(d, target, half=True, forced=None, cost_scale=1.0):
    """target：t 日收盤決定的目標水位（t+1 開盤執行）。回傳逐日 DataFrame。"""
    O, C = d.etf_o.values, d.etf_c.values
    T = target.values
    F = forced.values if forced is not None else np.zeros(len(T), bool)
    n = len(T)
    w = 0.0  # 收盤後實際比重
    eff = np.nan  # 目前追求的目標
    pending = None
    ret = np.zeros(n)
    cost = np.zeros(n)
    wh = np.zeros(n)
    turn = np.zeros(n)
    sw = np.zeros(n, bool)
    months = d.index.month.values
    for t in range(1, n):
        g_on = O[t] / C[t - 1]
        g_day = C[t] / O[t]
        # 隔夜
        v = 1 + w * (g_on - 1)
        w_open = w * g_on / v if v > 0 else 0.0
        tt = T[t - 1]
        new = w_open
        if not np.isnan(tt):
            if np.isnan(eff) or tt != eff:  # 新決策
                sw[t] = not np.isnan(eff)
                eff = tt
                if half and sw[t] and not F[t - 1]:
                    new = w_open + 0.5 * (tt - w_open)
                    pending = tt
                else:
                    new, pending = tt, None
            elif pending is not None and pending == tt:  # 隔天補另一半
                new, pending = tt, None
            elif months[t] != months[t - 1] and abs(w_open - eff) > REBAL_BAND:
                new = eff  # 月初漂移再平衡
        dw = new - w_open
        c_ = (dw * BUY_COST if dw > 0 else -dw * SELL_COST) * cost_scale
        cost[t] = v * c_ if v > 0 else 0.0
        turn[t] = abs(dw)
        # 盤中
        v2 = (1 - c_) * (1 + new * (g_day - 1))
        ret[t] = v * v2 - 1
        w = new * g_day / (1 + new * (g_day - 1))
        wh[t] = new
    return pd.DataFrame({"ret": ret, "cost": cost, "w": wh, "turn": turn, "switch": sw}, index=d.index)


def fixed(d, w):
    return simulate(d, pd.Series(w, index=d.index), half=False)


# ============================================================ metrics
def metrics(s, a, b):
    x = s.loc[a:b]
    r = x.ret
    eq = (1 + r).cumprod()
    yrs = (x.index[-1] - x.index[0]).days / 365.25
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    vol = r.std() * np.sqrt(252)
    mdd = (eq / eq.cummax() - 1).min()
    return {
        "年化報酬": cagr, "年化波動": vol, "最大回撤": mdd,
        "Sharpe": r.mean() * 252 / vol if vol > 0 else np.nan,
        "每年切換": x.switch.sum() / yrs, "成本拖累/年": x.cost.sum() / yrs,
        "平均曝險": x.w.mean(), "Calmar": cagr / -mdd if mdd < 0 else np.nan,
    }


def sharpe(r):
    s = r.std()
    return r.mean() / s * np.sqrt(252) if s > 0 else np.nan


def boot_sharpe_diff(r1, r2, n=2000, block=20, seed=SEED):
    """平穩區塊 bootstrap：P(Sharpe(r1) - Sharpe(r2) <= 0)。"""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(r1), np.asarray(r2)
    m = len(a)
    obs = sharpe(pd.Series(a)) - sharpe(pd.Series(b))
    diffs = np.empty(n)
    k = np.arange(m)
    for i0 in range(0, n, 250):
        nn = min(250, n - i0)
        newb = rng.random((nn, m)) < 1.0 / block
        newb[:, 0] = True
        laststart = np.maximum.accumulate(np.where(newb, k, 0), axis=1)
        starts = rng.integers(m, size=(nn, m))
        idx = (np.take_along_axis(starts, laststart, axis=1) + (k - laststart)) % m
        aa, bb = a[idx], b[idx]
        diffs[i0:i0 + nn] = (aa.mean(1) / aa.std(1) - bb.mean(1) / bb.std(1)) * np.sqrt(252)
    return obs, (diffs <= 0).mean(), np.percentile(diffs, [5, 95])


# ============================================================ factors
def factor_corr(d):
    p = lambda k: pd.read_csv(os.path.join(RD, f"stk_{k}.csv.gz"), index_col=0, parse_dates=True).reindex(d.index)
    C, H, L, V = p("close"), p("high"), p("low"), p("volume")
    ok = C.notna() & (V > 0)
    C = C.where(ok).ffill(limit=5)
    m = d.c
    r = C.pct_change(fill_method=None)
    rm = m.pct_change()
    f = {}
    f["rs20"] = C.pct_change(20, fill_method=None).sub(m.pct_change(20), axis=0)
    f["rs60"] = C.pct_change(60, fill_method=None).sub(m.pct_change(60), axis=0)
    f["c_ma20"] = C / C.rolling(20).mean() - 1
    f["c_ma60"] = C / C.rolling(60).mean() - 1
    # 60 日下行 beta：只用大盤下跌日
    I = (rm < 0).astype(float)
    xr = r.mul(I, axis=0)
    yr = (rm * I)
    cnt = r.notna().mul(I, axis=0).rolling(60).sum()
    Sx = xr.fillna(0).rolling(60).sum()
    Sy = r.notna().mul(yr, axis=0).rolling(60).sum()
    Sxy = xr.mul(rm, axis=0).fillna(0).rolling(60).sum()
    Syy = r.notna().mul(yr ** 2, axis=0).rolling(60).sum()
    f["down_beta60"] = ((Sxy - Sx * Sy / cnt) / (Syy - Sy ** 2 / cnt)).where(cnt >= 15)
    pc = C.shift()
    tr = np.maximum(H - L, np.maximum((H - pc).abs(), (L - pc).abs()))
    f["atr_pct"] = tr.rolling(14).mean() / C
    f["dist_high20"] = C / H.rolling(20).max() - 1
    # 每週最後一個交易日
    wk = d.index.to_series().groupby(d.index.to_period("W")).max()
    wk = wk[(wk >= START)].values
    pos = {dt: i for i, dt in enumerate(d.index)}
    Cv = C.values
    names = list(f) + ["mdd60"]
    mats, rows = [], []
    for dt in wk:
        i = pos[pd.Timestamp(dt)]
        win = Cv[i - 59:i + 1]
        full = ~np.isnan(win).any(axis=0)
        w0 = np.where(np.isnan(win), 1.0, win)
        mdd = np.where(full, (w0 / np.maximum.accumulate(w0, axis=0) - 1).min(axis=0), np.nan)
        X = pd.DataFrame({k: v.iloc[i].values for k, v in f.items()}, index=C.columns)
        X["mdd60"] = mdd
        X = X.replace([np.inf, -np.inf], np.nan).dropna()
        if len(X) < 100:
            continue
        mats.append(X.rank().corr().values)
        rows.append(pd.Timestamp(dt))
    A = np.array(mats)
    mean = pd.DataFrame(A.mean(axis=0), index=names, columns=names)
    share = pd.DataFrame((np.abs(A) > 0.6).mean(axis=0), index=names, columns=names)
    rws = np.array(rows)
    is_m = pd.DataFrame(A[rws <= IS_END].mean(axis=0), index=names, columns=names)
    oos_m = pd.DataFrame(A[rws >= OOS_START].mean(axis=0), index=names, columns=names)
    return mean, share, is_m, oos_m, len(rows)


# ============================================================ main
def candidate_grid():
    g = []
    for kind in ("ema", "ema_ratio"):
        for nspan in (3, 5, 10, 20):
            g.append(("a", f"a:{kind}{nspan}", {"fx": (kind, nspan)}))
    for k in (0.5, 1.0):
        g.append(("b", f"b:atr{k}", {"buf": ("atr", k)}))
    g.append(("b", "b:confirm2", {"buf": ("confirm", 2)}))
    for th in (0.4, 0.5, 0.6):
        g.append(("c", f"c:breadth{th}", {"breadth": th}))
    for nn in (10, 20, 40):
        g.append(("d", f"d:low{nn}", {"exit": ("lowN", nn)}))
    for k in (2, 3, 4):
        g.append(("d", f"d:atrstop{k}", {"exit": ("atr", k)}))
    return g


def fmt_table(rows, cols):
    pct = {"年化報酬", "年化波動", "最大回撤", "成本拖累/年", "平均曝險"}
    out = ["| 策略 | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for name, m in rows:
        cells = []
        for k in cols:
            v = m[k]
            if k in pct:
                cells.append(f"{v * 100:.2f}%")
            elif k == "每年切換":
                cells.append(f"{v:.1f}")
            else:
                cells.append(f"{v:.2f}")
        out.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def main():
    os.makedirs(OUT, exist_ok=True)
    d = load("--fetch" in sys.argv)
    end = d.index[-1]
    segs = {"訓練 2015–2021": (START, IS_END), f"樣本外 2022–{end:%Y-%m-%d}": (OOS_START, end),
            f"全期 2015–{end:%Y-%m-%d}": (START, end)}
    seg_keys = list(segs)

    runs = {}
    base = regime_targets(d, {})
    runs["現行規則"] = simulate(d, base.target, forced=base.forced)
    ref = {
        "參考:無遲滯(12/4前)": {"buf": ("none",)},
        "參考:無強制出場": {"exit": ("none",)},
        "參考:強制出場字面版(線沿用、不鎖定)": {"exit": ("riskoff_low_literal",)},
        "參考:出場線改用決策日盤中低點": {"exit": ("riskoff_intraday",)},
        "參考:強制出場=近20日最低收盤(簡化版)": {"exit": ("lowN", 20)},
        "參考:≥60MA→50%否則10%": {"simple": (0.5, 0.1)},
    }
    tgts = {"現行規則": base}
    for k, cfg in ref.items():
        tg = regime_targets(d, cfg)
        tgts[k] = tg
        runs[k] = simulate(d, tg.target, forced=tg.forced)
    runs["參考:現行規則不分批"] = simulate(d, base.target, half=False, forced=base.forced)
    runs["參考:現行規則零成本"] = simulate(d, base.target, forced=base.forced, cost_scale=0.0)
    for w in (1.0, 0.5, 0.3):
        runs[f"固定 {int(w * 100)}% 0050"] = fixed(d, w)

    # 候選
    cand = {}
    for dim, name, cfg in candidate_grid():
        tg = regime_targets(d, cfg)
        cand[name] = (dim, simulate(d, tg.target, forced=tg.forced), tg)

    # 全部結果表
    allrows = []
    def add(name, s, group):
        for sk, (a, b) in segs.items():
            m = metrics(s, a, b)
            allrows.append({"策略": name, "組別": group, "期間": sk, **m})
    for k, s in runs.items():
        add(k, s, "基準/參考" if k != "現行規則" else "現行")
    for k, (dim, s, _) in cand.items():
        add(k, s, f"候選{dim}")
    # 平均曝險相同的固定比例（各期間分別配對）
    matched = {}
    for sk, (a, b) in segs.items():
        wbar = runs["現行規則"].loc[a:b].w.mean()
        s = fixed(d, round(wbar, 4))
        matched[sk] = (wbar, s)
        m = metrics(s, a, b)
        allrows.append({"策略": f"固定=現行平均曝險({wbar * 100:.1f}%)", "組別": "基準", "期間": sk, **m})
    res = pd.DataFrame(allrows)
    res.to_csv(os.path.join(OUT, "regime_all_strategies.csv"), index=False, float_format="%.6f")

    # 選參：每個維度取訓練期 Sharpe 最高
    tr = res[(res["期間"] == seg_keys[0]) & res["組別"].str.startswith("候選")]
    picks = {}
    for dim in "abcd":
        sub = tr[tr["組別"] == f"候選{dim}"].sort_values("Sharpe", ascending=False)
        picks[dim] = sub.iloc[0]["策略"]

    cols = ["年化報酬", "年化波動", "最大回撤", "Sharpe", "Calmar", "每年切換", "成本拖累/年", "平均曝險"]
    md = [f"# Regime 回測表格（自動產生；資料迄 {end:%Y-%m-%d}）\n"]
    main_names = ["現行規則", "固定 100% 0050", "固定 30% 0050", "固定 50% 0050"]
    for sk, (a, b) in segs.items():
        rows = [(nm, metrics(runs[nm], a, b)) for nm in main_names]
        wbar, s = matched[sk]
        rows.insert(1, (f"固定 {wbar * 100:.1f}%（=現行平均曝險）", metrics(s, a, b)))
        for dim in "abcd":
            rows.append((f"候選({dim}) {picks[dim]}", metrics(cand[picks[dim]][1], a, b)))
        for nm in ref:
            rows.append((nm, metrics(runs[nm], a, b)))
        rows.append(("參考:現行規則不分批", metrics(runs["參考:現行規則不分批"], a, b)))
        rows.append(("參考:現行規則零成本", metrics(runs["參考:現行規則零成本"], a, b)))
        md += [f"\n## {sk}\n", fmt_table(rows, cols)]

    # 候選完整網格（訓練/樣本外 Sharpe）
    md.append("\n## 候選完整網格（選參只看訓練期 Sharpe）\n")
    md.append("| 候選 | 訓練 Sharpe | 訓練年化 | 訓練MDD | 樣本外 Sharpe | 樣本外年化 | 樣本外MDD | 樣本外曝險 | 樣本外切換/年 |")
    md.append("|---|---|---|---|---|---|---|---|---|")
    for k, (dim, s, _) in cand.items():
        mi, mo = metrics(s, *segs[seg_keys[0]]), metrics(s, *segs[seg_keys[1]])
        star = " ★" if picks[dim] == k else ""
        md.append(f"| {k}{star} | {mi['Sharpe']:.2f} | {mi['年化報酬'] * 100:.2f}% | {mi['最大回撤'] * 100:.1f}% | "
                  f"{mo['Sharpe']:.2f} | {mo['年化報酬'] * 100:.2f}% | {mo['最大回撤'] * 100:.1f}% | "
                  f"{mo['平均曝險'] * 100:.1f}% | {mo['每年切換']:.1f} |")

    # Bootstrap Sharpe 差
    md.append("\n## Sharpe 差異的區塊 bootstrap（平穩 bootstrap，平均區塊 20 日，2000 次）\n")
    md.append("| 比較 | 期間 | Sharpe 差 | P(差 ≤ 0) | 90% 區間 |")
    md.append("|---|---|---|---|---|")
    boots = []
    for sk in seg_keys:
        a, b = segs[sk]
        r0 = runs["現行規則"].loc[a:b].ret
        pairs = [("現行規則 vs 固定同曝險", r0, matched[sk][1].loc[a:b].ret),
                 ("現行規則 vs 100% 0050", r0, runs["固定 100% 0050"].loc[a:b].ret)]
        pairs.append(("現行規則零成本 vs 固定同曝險", runs["參考:現行規則零成本"].loc[a:b].ret,
                      matched[sk][1].loc[a:b].ret))
        for dim in "abcd":
            pairs.append((f"候選({dim}) {picks[dim]} vs 現行規則", cand[picks[dim]][1].loc[a:b].ret, r0))
        pairs.append((f"候選(a) {picks['a']} vs 100% 0050", cand[picks["a"]][1].loc[a:b].ret,
                      runs["固定 100% 0050"].loc[a:b].ret))
        pairs.append(("參考:≥60MA→50%否則10% vs 100% 0050", runs["參考:≥60MA→50%否則10%"].loc[a:b].ret,
                      runs["固定 100% 0050"].loc[a:b].ret))
        for nm, x, y in pairs:
            obs, pv, ci = boot_sharpe_diff(x.values, y.values)
            boots.append({"比較": nm, "期間": sk, "差": obs, "p": pv, "lo": ci[0], "hi": ci[1]})
            md.append(f"| {nm} | {sk} | {obs:+.3f} | {pv:.3f} | [{ci[0]:+.2f}, {ci[1]:+.2f}] |")
    pd.DataFrame(boots).to_csv(os.path.join(OUT, "regime_bootstrap.csv"), index=False, float_format="%.4f")

    # Regime 時間分布與現況
    md.append("\n## 現行規則：各 Regime 天數占比與隔日 0050 報酬\n")
    md.append("| Regime | 期間 | 天數占比 | 該狀態下 0050 日均報酬(年化) | 日波動(年化) |")
    md.append("|---|---|---|---|---|")
    nxt = (d.etf_c.shift(-1) / d.etf_c - 1)
    for sk in seg_keys[:2]:
        a, b = segs[sk]
        x = base.loc[a:b]
        for L in (3, 2, 1, 0):
            mask = x.level == L
            rr = nxt.loc[a:b][mask]
            md.append(f"| {NAMES[L]} | {sk} | {mask.mean() * 100:.1f}% | {rr.mean() * 252 * 100:.1f}% | "
                      f"{rr.std() * np.sqrt(252) * 100:.1f}% |")
        fm = x.forced.mean()
        md.append(f"| (強制 0%) | {sk} | {fm * 100:.1f}% | - | - |")
    last = base.iloc[-1]
    md.append(f"\n最新判定（{end:%Y-%m-%d} 收盤）：{NAMES[int(last.level)]}，目標 {last.target * 100:.0f}%"
              f"{'（強制出場）' if last.forced else ''}；加權 {d.c.iloc[-1]:.0f}，MA20 {d.ma20.iloc[-1]:.0f}，"
              f"MA60 {d.ma60.iloc[-1]:.0f}，外資5日 {d.f5.iloc[-1] / 1e8:.0f} 億，10日 {d.f10.iloc[-1] / 1e8:.0f} 億。")

    # 逐年
    md.append("\n## 逐年報酬：現行規則 vs 固定同曝險（全期平均曝險）vs 100% 0050\n")
    wfull = matched[seg_keys[2]][1]
    yr = pd.DataFrame({
        "現行規則": runs["現行規則"].ret, "固定同曝險": wfull.ret, "100% 0050": runs["固定 100% 0050"].ret,
        "平均曝險": runs["現行規則"].w,
    }).loc[START:end]
    g = yr.groupby(yr.index.year)
    tab = pd.DataFrame({k: g[k].apply(lambda r: (1 + r).prod() - 1) for k in ["現行規則", "固定同曝險", "100% 0050"]})
    tab["現行曝險"] = g["平均曝險"].mean()
    md.append("| 年 | 現行規則 | 固定同曝險 | 100% 0050 | 現行平均曝險 |")
    md.append("|---|---|---|---|---|")
    for y, rw in tab.iterrows():
        md.append(f"| {y} | {rw['現行規則'] * 100:.1f}% | {rw['固定同曝險'] * 100:.1f}% | {rw['100% 0050'] * 100:.1f}% | "
                  f"{rw['現行曝險'] * 100:.1f}% |")
    tab.to_csv(os.path.join(OUT, "regime_yearly.csv"), float_format="%.4f")

    # 因子相關
    mean, share, is_m, oos_m, nw = factor_corr(d)
    mean.to_csv(os.path.join(OUT, "factor_corr_mean.csv"), float_format="%.3f")
    share.to_csv(os.path.join(OUT, "factor_corr_share_gt06.csv"), float_format="%.3f")
    is_m.to_csv(os.path.join(OUT, "factor_corr_train.csv"), float_format="%.3f")
    oos_m.to_csv(os.path.join(OUT, "factor_corr_oos.csv"), float_format="%.3f")
    md.append(f"\n## 量化選股因子：每週截面 Spearman 平均（{nw} 週）\n")
    names = list(mean.columns)
    md.append("| | " + " | ".join(names) + " |")
    md.append("|---|" + "---|" * len(names))
    for i in names:
        cells = []
        for j in names:
            v = mean.loc[i, j]
            cells.append("—" if i == j else (f"**{v:+.2f}**" if abs(v) > 0.6 else f"{v:+.2f}"))
        md.append(f"| {i} | " + " | ".join(cells) + " |")
    md.append("\n|ρ| > 0.6 的組合（平均ρ／訓練／樣本外／|ρ|>0.6 的週數占比）：")
    for a_i, i in enumerate(names):
        for j in names[a_i + 1:]:
            if abs(mean.loc[i, j]) > 0.6:
                md.append(f"- {i} × {j}：{mean.loc[i, j]:+.2f} / {is_m.loc[i, j]:+.2f} / {oos_m.loc[i, j]:+.2f} / "
                          f"{share.loc[i, j] * 100:.0f}%")

    with open(os.path.join(OUT, "regime_tables.md"), "w") as fh:
        fh.write("\n".join(md) + "\n")
    # 逐日序列（供檢查）
    pd.DataFrame({"level": base.level, "target": base.target, "forced": base.forced,
                  "w": runs["現行規則"].w, "ret": runs["現行規則"].ret, "taiex": d.c, "ma20": d.ma20,
                  "ma60": d.ma60, "f5": d.f5, "f10": d.f10, "breadth": d.breadth}).to_csv(
        os.path.join(OUT, "regime_daily_current.csv"), float_format="%.6f")
    print("\n".join(md))
    print("picks", picks)


if __name__ == "__main__":
    main()
