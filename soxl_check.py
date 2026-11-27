#!/usr/bin/env python3
"""
SOXL 멀티타임프레임 체크 (1회 실행형) — GitHub Actions용
  4시간봉 = 추세 필터 / 1시간봉 = 셋업 / 15분봉 = 트리거
실행할 때마다: 신호 판단 → 새 신호면 텔레그램 전송 → docs/ 대시보드 갱신 → state.json 저장
"""
import datetime as dt
import json
import os
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import yfinance as yf

# ───────── 파라미터 ─────────
SYMBOL = "SOXL"
RSI_N, EMA_FAST, EMA_SLOW, ATR_N, VOL_N = 14, 20, 50, 14, 20
PIVOT_W = 5
ZONE_ATR = 1.0
RVOL_MIN = 1.2
BUY_RSI_1H, BUY_RSI_15M = 40, 40
HOT_RSI_1H, SELL_RSI_15M = 70, 60

TG_TOKEN, TG_CHAT = os.getenv("TG_TOKEN"), os.getenv("TG_CHAT")
ET, KST = ZoneInfo("America/New_York"), ZoneInfo("Asia/Seoul")
STATE = "state.json"


# ───────── 지표 ─────────
def rsi(c, n=RSI_N):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def atr(df, n=ATR_N):
    pc = df.Close.shift()
    tr = pd.concat([df.High - df.Low, (df.High - pc).abs(), (df.Low - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def prep(df):
    df = df.copy()
    df["rsi"] = rsi(df.Close)
    df["ema_f"] = df.Close.ewm(span=EMA_FAST, adjust=False).mean()
    df["ema_s"] = df.Close.ewm(span=EMA_SLOW, adjust=False).mean()
    df["atr"] = atr(df)
    df["rvol"] = df.Volume / df.Volume.rolling(VOL_N).mean()
    return df


def swing_levels(df, w=PIVOT_W):
    hi, lo = df.High.values, df.Low.values
    sup, res = [], []
    for i in range(w, len(df) - w):
        if hi[i] == hi[i - w:i + w + 1].max():
            res.append(float(hi[i]))
        if lo[i] == lo[i - w:i + w + 1].min():
            sup.append(float(lo[i]))
    return sup, res


def num(x, d=2):
    return round(float(x), d) if pd.notna(x) else None


def load():
    t = yf.Ticker(SYMBOL)
    m15 = t.history(period="30d", interval="15m")
    h1 = t.history(period="180d", interval="1h")
    h4 = h1.resample("4h", offset="30min").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    ).dropna()
    return prep(m15), prep(h1), prep(h4)


# ───────── 신호 판단 ─────────
def evaluate(m15, h1, h4):
    a = h4.iloc[-1]
    b, b_prev = h1.iloc[-2], h1.iloc[-3]
    c, c_prev = m15.iloc[-2], m15.iloc[-3]

    price = float(c.Close)
    sup, res = swing_levels(h1.iloc[:-1])
    s = max([x for x in sup if x < price], default=None)
    r = min([x for x in res if x > price], default=None)
    tol = ZONE_ATR * float(b.atr)
    near_sup = s is not None and price - s <= tol
    near_res = r is not None and r - price <= tol

    uptrend = bool(a.Close > a.ema_s and a.ema_f > a.ema_s)
    dip = bool(h1.rsi.iloc[-6:-1].min() <= BUY_RSI_1H)
    turning = bool(b.rsi > b_prev.rsi)
    trig_long = bool(c_prev.rsi < BUY_RSI_15M <= c.rsi)
    vol_ok = bool(c.rvol >= RVOL_MIN)
    setup_long = uptrend and near_sup and dip and turning
    hot = bool(h1.rsi.iloc[-6:-1].max() >= HOT_RSI_1H or (near_res and b.rsi >= 60))
    trig_sell = bool(c_prev.rsi > SELL_RSI_15M >= c.rsi)

    stop = s - 0.5 * float(b.atr) if s else None
    info = (f"{SYMBOL} ${price:.2f}\nRSI 15m {c.rsi:.0f} / 1h {b.rsi:.0f} / 4h {a.rsi:.0f}\n"
            f"거래량 {c.rvol:.1f}x | 지지 {f'${s:.2f}' if s else '-'} / 저항 {f'${r:.2f}' if r else '-'}")

    signals = []
    if setup_long and trig_long and vol_ok:
        signals.append((("BUY", h1.index[-2]),
                        f"🟢 매수 신호\n{info}\n손절 참고 ${stop:.2f} / 1차 목표 {f'${r:.2f}' if r else '-'}"))
    elif setup_long:
        signals.append((("WATCH", h1.index[-2]), f"👀 매수 관심 (15분 트리거 대기)\n{info}"))
    if hot and trig_sell:
        signals.append((("SELL", m15.index[-2]), f"🔴 익절/비중축소 신호\n{info}"))
    if a.Close < a.ema_s:
        signals.append((("NO_TRADE", h4.index[-1]), f"⚠️ 4시간봉 EMA{EMA_SLOW} 아래 — 신규 매수 보류\n{info}"))

    if hot and trig_sell:
        state = "SELL"
    elif setup_long and trig_long and vol_ok:
        state = "BUY"
    elif setup_long:
        state = "WATCH"
    elif a.Close < a.ema_s:
        state = "NO_TRADE"
    else:
        state = "WAIT"

    snap = {
        "price": num(price), "state": state,
        "updated": dt.datetime.now(KST).strftime("%m-%d %H:%M KST"),
        "bar_time": c.name.astimezone(KST).strftime("%m-%d %H:%M KST"),
        "tf": [
            {"name": "4시간", "rsi": num(a.rsi, 0), "rvol": num(a.rvol, 1), "trend": "상승" if uptrend else "하락/횡보"},
            {"name": "1시간", "rsi": num(b.rsi, 0), "rvol": num(b.rvol, 1), "trend": "상승" if b.ema_f > b.ema_s else "하락/횡보"},
            {"name": "15분", "rsi": num(c.rsi, 0), "rvol": num(c.rvol, 1), "trend": "상승" if c.ema_f > c.ema_s else "하락/횡보"},
        ],
        "levels": {"sup": num(s), "res": num(r), "stop": num(stop)},
        "checks": [
            ["4h 상승추세 (종가>EMA50, EMA20>EMA50)", uptrend],
            ["1h 지지선 근접", bool(near_sup)],
            [f"1h RSI 최근 {BUY_RSI_1H} 이하로 눌림", dip],
            ["1h RSI 반등 중", turning],
            [f"15m RSI {BUY_RSI_15M} 상향 돌파", trig_long],
            [f"15m 거래량 {RVOL_MIN}배 이상", vol_ok],
        ],
        "hot": hot,
    }
    return snap, signals


# ───────── 모바일 화면 (docs/index.html) ─────────
PAGE = r"""<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta name="apple-mobile-web-app-capable" content="yes"><title>SOXL 알림</title>
<style>
:root{--bg:#0d1117;--card:#161b22;--tx:#e6edf3;--mut:#8b949e;--g:#3fb950;--r:#f85149;--y:#d29922}
*{box-sizing:border-box}
body{margin:0;padding:12px;padding-top:max(12px,env(safe-area-inset-top));background:var(--bg);color:var(--tx);font:15px -apple-system,system-ui,sans-serif}
.card{background:var(--card);border-radius:12px;padding:14px;margin-bottom:10px}
h1{margin:0;font-size:30px}.mut{color:var(--mut);font-size:12px}
.badge{display:inline-block;padding:5px 12px;border-radius:99px;font-weight:700;font-size:14px;margin-top:8px;color:#000}
.row{display:flex;justify-content:space-between;align-items:center;margin:8px 0}
.bar{position:relative;height:8px;background:#30363d;border-radius:4px;margin:8px 0 4px}
.bar b{position:absolute;top:0;width:1px;height:8px;background:#8b949e}
.bar i{position:absolute;top:-3px;width:5px;height:14px;background:#fff;border-radius:3px}
.ok{color:var(--g)}.no{color:var(--mut)}.msg{white-space:pre-wrap;font-size:13px;border-top:1px solid #30363d;padding:8px 0}
</style></head><body><div id="app">불러오는 중…</div>
<script>
const S={BUY:["🟢 매수 신호","var(--g)"],WATCH:["👀 관심 · 15분 트리거 대기","var(--y)"],SELL:["🔴 익절/비중축소","var(--r)"],NO_TRADE:["⛔ 4h 하락 · 매수 보류","var(--r)"],WAIT:["⏳ 대기","#8b949e"]};
const bar=v=>`<div class="bar"><b style="left:30%"></b><b style="left:70%"></b><i style="left:calc(${v||0}% - 2px)"></i></div>`;
async function load(){
  const app=document.getElementById("app");
  try{
    const d=await (await fetch("data.json?t="+Date.now())).json();
    const st=S[d.state];
    app.innerHTML=`
    <div class="card"><div class="mut">SOXL · 기준봉 ${d.bar_time}</div>
      <h1>$${d.price}</h1>
      <span class="badge" style="background:${st[1]}">${st[0]}</span>
      <div class="mut" style="margin-top:8px">업데이트 ${d.updated} (약 5~10분 주기)</div></div>
    ${d.tf.map(t=>`<div class="card"><div class="row"><b>${t.name}봉</b><span class="mut">추세 ${t.trend} · 거래량 ${t.rvol??"-"}x</span></div>
      <div class="row"><span class="mut">RSI</span><b>${t.rsi??"-"}</b></div>${bar(t.rsi)}</div>`).join("")}
    <div class="card"><b>지지 · 저항</b>
      <div class="row"><span class="mut">저항(목표)</span><b>${d.levels.res?"$"+d.levels.res:"-"}</b></div>
      <div class="row"><span class="mut">지지</span><b>${d.levels.sup?"$"+d.levels.sup:"-"}</b></div>
      <div class="row"><span class="mut">손절 참고</span><b>${d.levels.stop?"$"+d.levels.stop:"-"}</b></div></div>
    <div class="card"><b>매수 조건 체크</b>${d.checks.map(c=>`<div class="row"><span class="${c[1]?"ok":"no"}">${c[1]?"✔":"✘"} ${c[0]}</span></div>`).join("")}
      ${d.hot?'<div class="row"><span style="color:var(--r)">🔥 1h 과열/저항 구간</span></div>':""}</div>
    <div class="card"><b>최근 알림</b>${d.history.length?d.history.map(h=>`<div class="msg"><span class="mut">${h.t}</span>\n${h.msg}</div>`).join(""):'<div class="mut" style="padding-top:8px">아직 없음</div>'}</div>`;
  }catch(e){app.textContent="데이터를 불러오지 못했어요. Actions를 한 번 실행했는지 확인하세요."}
}
load();setInterval(load,60000);
</script></body></html>"""


# ───────── 실행 ─────────
def market_open():
    n = dt.datetime.now(ET)
    return n.weekday() < 5 and dt.time(9, 30) <= n.time() <= dt.time(16, 5)


def send(msg):
    stamp = dt.datetime.now(KST).strftime("%m-%d %H:%M")
    print(f"[{stamp} KST]\n{msg}\n", flush=True)
    if TG_TOKEN and TG_CHAT:
        try:
            requests.post(f"https://api.telegram.org/bot{TG_TOKEN}/sendMessage",
                          data={"chat_id": TG_CHAT, "text": f"[{stamp} KST]\n{msg}"}, timeout=10)
        except Exception as e:
            print("텔레그램 전송 오류:", e)
    return stamp


def main():
    force = os.getenv("FORCE") == "true"   # 수동 실행 시 장 마감이어도 화면 갱신
    is_open = market_open()
    if not (is_open or force):
        print("장 마감 — 건너뜀")
        return

    state = json.load(open(STATE)) if os.path.exists(STATE) else {"seen": [], "history": []}
    snap, signals = evaluate(*load())

    if is_open:
        for (kind, ts), msg in signals:
            key = f"{kind}|{ts.isoformat()}"
            if key not in state["seen"]:   # 같은 봉에서 중복 알림 방지
                state["seen"].append(key)
                stamp = send(msg)
                state["history"].insert(0, {"t": stamp, "kind": kind, "msg": msg})
    state["seen"] = state["seen"][-300:]
    state["history"] = state["history"][:20]

    os.makedirs("docs", exist_ok=True)
    with open("docs/data.json", "w", encoding="utf-8") as f:
        json.dump({**snap, "history": state["history"]}, f, ensure_ascii=False)
    with open("docs/index.html", "w", encoding="utf-8") as f:
        f.write(PAGE)
    with open(STATE, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False)


if __name__ == "__main__":
    main()
