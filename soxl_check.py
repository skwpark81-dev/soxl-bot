#!/usr/bin/env python3
"""
SOXL 1시간 리포트 봇 (GitHub Actions 1회 실행형)
- 데이터: Binance SOXLUSDT 선물(24시간)을 Coinalyze API로 수신. 실패하면 Yahoo SOXL로 자동 대체
- 15분/1시간/4시간봉 각각 [매수 / 매도 / 중립] 판정 (확정봉 기준)
- 실행 때마다 텔레그램 1회 전송 + docs/ 모바일 화면 갱신
"""
import datetime as dt
import json
import os
import time
from zoneinfo import ZoneInfo

import pandas as pd
import requests

# ───────── 파라미터 ─────────
SYMBOL = "SOXLUSDT"
RSI_N, EMA_FAST, EMA_SLOW, ATR_N, VOL_N = 14, 20, 50, 14, 20
PIVOT_W = 5        # 스윙 고/저점 좌우 봉 수
ZONE_ATR = 1.0     # 지지/저항 '근접' 기준 (해당 봉 ATR 배수)
RVOL_MIN = 1.2     # 거래량 배수 기준
BUY_RSI = 40       # 최근 6봉 RSI가 이 값 이하로 눌린 뒤 반등하면 매수 후보
SELL_RSI = 65      # 최근 6봉 RSI가 이 값 이상으로 과열된 뒤 꺾이면 매도 후보
ADX_N = 14
ADX_STRONG = 25   # ADX가 이 값 이상이면 '강한 추세' → 역추세 신호 보류

TG_TOKEN, TG_CHAT = os.getenv("TG_TOKEN"), os.getenv("TG_CHAT")
CZ_KEY = os.getenv("COINALYZE_KEY")
KST = ZoneInfo("Asia/Seoul")
STATE = "state.json"
TFS = [("15분", "15m"), ("1시간", "1h"), ("4시간", "4h")]
SEC = {"15m": 900, "1h": 3600, "4h": 14400}
ICON = {"BUY": "🟢 매수", "SELL": "🔴 매도", "NEUTRAL": "⚪ 중립", "MIXED": "⚪ 혼조"}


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


def adx(df, n=ADX_N):
    up, dn = df.High.diff(), -df.Low.diff()
    pdm = ((up > dn) & (up > 0)) * up
    mdm = ((dn > up) & (dn > 0)) * dn
    a = atr(df, n)
    pdi = 100 * pdm.ewm(alpha=1 / n, adjust=False).mean() / a
    mdi = 100 * mdm.ewm(alpha=1 / n, adjust=False).mean() / a
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi)
    return dx.ewm(alpha=1 / n, adjust=False).mean(), pdi, mdi


def prep(df):
    df = df.copy()
    df["rsi"] = rsi(df.Close)
    df["atr"] = atr(df)
    df["rvol"] = df.Volume / df.Volume.rolling(VOL_N).mean()
    df["adx"], df["pdi"], df["mdi"] = adx(df)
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


# ───────── 데이터 ─────────
CZ = "https://api.coinalyze.net/v1"
CZ_IV = {"15m": "15min", "1h": "1hour", "4h": "4hour"}


def from_coinalyze():
    if not CZ_KEY:
        raise RuntimeError("COINALYZE_KEY 없음")
    h = {"api_key": CZ_KEY}
    mk = requests.get(f"{CZ}/future-markets", headers=h, timeout=20)
    mk.raise_for_status()
    cands = [m["symbol"] for m in mk.json() if m.get("symbol_on_exchange") == SYMBOL]
    if not cands:
        raise RuntimeError("Coinalyze에서 SOXLUSDT를 못 찾음")
    sym = next((x for x in cands if x.endswith(".A")), cands[0])   # .A = Binance
    now, out = int(time.time()), {}
    for key, iv in CZ_IV.items():
        r = requests.get(f"{CZ}/ohlcv-history", headers=h, timeout=20,
                         params={"symbols": sym, "interval": iv, "from": now - 500 * SEC[key], "to": now})
        r.raise_for_status()
        df = pd.DataFrame(r.json()[0]["history"]).rename(
            columns={"o": "Open", "h": "High", "l": "Low", "c": "Close", "v": "Volume"})
        df.index = pd.to_datetime(df.t, unit="s", utc=True)
        out[key] = df[["Open", "High", "Low", "Close", "Volume"]].astype(float)
    return out, f"Binance SOXLUSDT via Coinalyze ({sym})"


def from_yahoo():
    import yfinance as yf
    t = yf.Ticker("SOXL")
    m15 = t.history(period="30d", interval="15m", prepost=True)
    h1 = t.history(period="180d", interval="1h", prepost=True)
    h4 = h1.resample("4h").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()
    return {"15m": m15, "1h": h1, "4h": h4}, "Yahoo SOXL (프리·애프터 포함, 미국 20~04시 제외)"


def load():
    try:
        return from_coinalyze()
    except Exception as e:
        print("Coinalyze 실패 → Yahoo로 대체:", e, flush=True)
        data, src = from_yahoo()
        return data, f"{src} ← Coinalyze 실패: {str(e)[:80]}"


def closed(df, key):
    """진행 중인 마지막 봉이면 제외"""
    end = df.index[-1] + pd.Timedelta(seconds=SEC[key])
    return df.iloc[:-1] if end > pd.Timestamp.now(tz="UTC") else df


def us_open():
    n = dt.datetime.now(ZoneInfo("America/New_York"))
    return n.weekday() < 5 and dt.time(9, 30) <= n.time() <= dt.time(16, 0)


# ───────── 판정 ─────────
def adx_view(c, p):
    """ADX/DI 기준 추세 해석: (BUY|SELL|RANGE, 설명)"""
    a, up = float(c.adx), float(c.pdi) > float(c.mdi)
    head = f"ADX {a:.0f}{'↑' if c.adx > p.adx else '↓'} (+DI {c.pdi:.0f}/-DI {c.mdi:.0f})"
    if a >= ADX_STRONG:
        return ("BUY", f"{head} 강한 상승추세 → 매수 우위 (눌림목 매수)") if up else \
               ("SELL", f"{head} 강한 하락추세 → 매도 우위 (반등 시 매도, 매수 보류)")
    if a >= 20:
        return ("BUY", f"{head} 상승추세 형성 중 → 매수 약한 우위") if up else \
               ("SELL", f"{head} 하락추세 형성 중 → 매도 약한 우위")
    return ("RANGE", f"{head} 횡보 → 지지선 매수 / 저항선 매도")


def judge(df):
    """확정봉 df 기준으로 매수/매도/중립 판정"""
    c, p = df.iloc[-1], df.iloc[-2]
    price = float(c.Close)
    sup, res = swing_levels(df.iloc[:-1])
    s = max([x for x in sup if x < price], default=None)
    r = min([x for x in res if x > price], default=None)
    tol = ZONE_ATR * float(c.atr)
    near_sup = s is not None and price - s <= tol
    near_res = r is not None and r - price <= tol
    vol_ok = bool(c.rvol >= RVOL_MIN)
    rmin, rmax = df.rsi.iloc[-6:].min(), df.rsi.iloc[-6:].max()

    raw_buy = rmin <= BUY_RSI and c.rsi > p.rsi and c.rsi < 55 and (near_sup or vol_ok)
    raw_sell = rmax >= SELL_RSI and c.rsi < p.rsi and c.rsi > 45 and (near_res or vol_ok)
    strong_dn = c.adx >= ADX_STRONG and c.mdi > c.pdi    # 강한 하락추세
    strong_up = c.adx >= ADX_STRONG and c.pdi > c.mdi    # 강한 상승추세
    buy = raw_buy and c.Close > c.Open and not strong_dn   # 양봉 확인 + 강한 하락추세 아님
    sell = raw_sell and c.Close < c.Open and not strong_up  # 음봉 확인 + 강한 상승추세 아님
    verdict = "BUY" if buy else "SELL" if sell else "NEUTRAL"

    why = [f"RSI {c.rsi:.0f}"]
    if raw_buy and not buy:
        why.append("매수 후보지만 보류(역추세/확인봉 부족)")
    if raw_sell and not sell:
        why.append("매도 후보지만 보류(역추세/확인봉 부족)")
    if verdict == "BUY":
        why.append("저점 후 반등")
    if verdict == "SELL":
        why.append("과열 후 꺾임")
    if near_sup:
        why.append("지지 근접")
    if near_res:
        why.append("저항 근접")
    if vol_ok:
        why.append(f"거래량 {c.rvol:.1f}x")
    bias, atxt = adx_view(c, p)
    return {
        "adx_bias": bias, "adx_txt": atxt,
        "verdict": verdict, "price": num(price), "rsi": num(c.rsi, 0), "rvol": num(c.rvol, 1),
        "sup": num(s), "res": num(r), "why": " · ".join(why),
        "bar": c.name.astimezone(KST).strftime("%m-%d %H:%M"),
    }


# ───────── 모바일 화면 (docs/index.html) ─────────
PAGE = r"""<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta name="apple-mobile-web-app-capable" content="yes"><title>SOXL 리포트</title>
<style>
:root{--bg:#0d1117;--card:#161b22;--tx:#e6edf3;--mut:#8b949e;--g:#3fb950;--r:#f85149}
*{box-sizing:border-box}
body{margin:0;padding:12px;padding-top:max(12px,env(safe-area-inset-top));background:var(--bg);color:var(--tx);font:15px -apple-system,system-ui,sans-serif}
.card{background:var(--card);border-radius:12px;padding:14px;margin-bottom:10px}
h1{margin:0;font-size:30px}.mut{color:var(--mut);font-size:12px}
.badge{display:inline-block;padding:5px 12px;border-radius:99px;font-weight:700;font-size:14px;color:#000}
.row{display:flex;justify-content:space-between;align-items:center;margin:8px 0}
.bar{position:relative;height:8px;background:#30363d;border-radius:4px;margin:8px 0 4px}
.bar b{position:absolute;top:0;width:1px;height:8px;background:#8b949e}
.bar i{position:absolute;top:-3px;width:5px;height:14px;background:#fff;border-radius:3px}
.msg{white-space:pre-wrap;font-size:13px;border-top:1px solid #30363d;padding:8px 0}
</style></head><body><div id="app">불러오는 중…</div>
<script>
const V={BUY:["🟢 매수","var(--g)"],SELL:["🔴 매도","var(--r)"],NEUTRAL:["⚪ 중립","#8b949e"],MIXED:["⚪ 혼조","#8b949e"]};
const AC={BUY:"var(--g)",SELL:"var(--r)",RANGE:"#d29922"};
const bar=v=>`<div class="bar"><b style="left:30%"></b><b style="left:70%"></b><i style="left:calc(${v||0}% - 2px)"></i></div>`;
async function load(){
  const app=document.getElementById("app");
  try{
    const d=await (await fetch("data.json?t="+Date.now())).json();
    const o=V[d.overall];
    app.innerHTML=`
    <div class="card"><div class="mut">SOXL · ${d.source}</div><h1>$${d.price}</h1>
      <span class="badge" style="background:${o[1]};margin-top:8px">종합 ${o[0]}</span>
      <div class="mut" style="margin-top:8px">업데이트 ${d.updated} · 1시간마다 갱신 · 확정봉 기준</div><div class="mut" style="margin-top:4px">${d.adx_sum||""}</div></div>
    ${d.tf.map(t=>{const v=V[t.verdict];return `<div class="card">
      <div class="row"><b>${t.name}봉</b><span class="badge" style="background:${v[1]}">${v[0]}</span></div>
      <div class="row"><span class="mut">RSI</span><b>${t.rsi??"-"}</b></div>${bar(t.rsi)}
      <div class="row"><span class="mut">저항 / 지지</span><b>${t.res?"$"+t.res:"-"} / ${t.sup?"$"+t.sup:"-"}</b></div>
      <div class="mut">${t.why}</div><div style="margin-top:6px;font-size:13px;color:${AC[t.adx_bias]}">${t.adx_txt}</div></div>`}).join("")}
    <div class="card"><b>최근 리포트</b>${d.history.length?d.history.map(h=>`<div class="msg"><span class="mut">${h.t}</span>\n${h.msg}</div>`).join(""):'<div class="mut" style="padding-top:8px">아직 없음</div>'}</div>`;
  }catch(e){app.textContent="데이터를 불러오지 못했어요. Actions를 한 번 실행했는지 확인하세요."}
}
load();setInterval(load,60000);
</script></body></html>"""


# ───────── 실행 ─────────
def send(msg):
    stamp = dt.datetime.now(KST).strftime("%m-%d %H:%M")
    print(f"[{stamp} KST]\n{msg}\n", flush=True)
    if TG_TOKEN and TG_CHAT:
        try:
            requests.post(f"https://api.telegram.org/bot{TG_TOKEN}/sendMessage",
                          data={"chat_id": TG_CHAT, "text": msg}, timeout=10)
        except Exception as e:
            print("텔레그램 전송 오류:", e)
    return stamp


def main():
    force = os.getenv("FORCE") == "true"   # 수동 실행이면 같은 시간대에도 다시 전송
    state = json.load(open(STATE)) if os.path.exists(STATE) else {}
    data, source = load()

    tfs = []
    for name, key in TFS:
        df = closed(prep(data[key]), key)   # 진행 중인 봉 제외
        tfs.append({"name": name, **judge(df)})
    votes = [t["verdict"] for t in tfs]
    overall = "BUY" if votes.count("BUY") >= 2 else "SELL" if votes.count("SELL") >= 2 else "MIXED"
    price = tfs[0]["price"]
    nb, ns, nr = (sum(t["adx_bias"] == k for t in tfs) for k in ("BUY", "SELL", "RANGE"))
    adx_sum = f"ADX 종합: 매수 우위 {nb}개 · 매도 우위 {ns}개 · 횡보 {nr}개"
    now = dt.datetime.now(KST).strftime("%m-%d %H:%M KST")

    history = state.get("history", [])
    key = tfs[1]["bar"]                      # 마지막 확정 1시간봉 시각 = 시간당 1회 전송 키
    if force or state.get("last_key") != key:
        lines = [f"⏰ SOXL 1시간 리포트 ({now})", f"가격 ${price} · {source}"]
        if not us_open():
            lines.append("🕒 미국장 마감 중 — 거래량이 얇아 신뢰도 낮음")
        lines.append("")
        for t in tfs:
            lines += [f"{t['name']}: {ICON[t['verdict']]} — {t['why']}", f"   ↳ {t['adx_txt']}"]
        lines += ["", adx_sum, f"종합: {ICON[overall]}" + ("" if overall != "MIXED" else " (2개 이상 같은 방향일 때만 매수/매도)")]
        msg = "\n".join(lines)
        stamp = send(msg)
        history.insert(0, {"t": stamp, "msg": msg})
        state["last_key"] = key
    state["history"] = history[:12]

    os.makedirs("docs", exist_ok=True)
    with open("docs/data.json", "w", encoding="utf-8") as f:
        json.dump({"price": price, "source": source, "updated": now, "overall": overall, "adx_sum": adx_sum,
                   "tf": tfs, "history": state["history"]}, f, ensure_ascii=False)
    with open("docs/index.html", "w", encoding="utf-8") as f:
        f.write(PAGE)
    with open(STATE, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False)


if __name__ == "__main__":
    main()
