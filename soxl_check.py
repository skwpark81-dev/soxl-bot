#!/usr/bin/env python3
"""
1시간 리포트 봇 (GitHub Actions) — SOXL·BTC·ETH·UNI·MORPHO·NEAR·AVAX
- 데이터: Binance 선물(…USDT)을 Coinalyze API로 수신. 실패하면 Yahoo로 대체
- 15분/1시간/4시간/일봉/주봉 각각 [매수 / 매도 / 중립] 판정 + VWMA·볼린저밴드·당일 VWAP(오전 9시~) 표시 (확정봉 기준)
- 종목마다 정해진 분(KST)에 텔레그램 전송, 못 보냈으면 다음 확인 때 자동 재전송 + 실행마다 docs/ 화면 갱신
- 종목 추가·발송 시각 변경: 아래 ALL_ASSETS 수정 (mins = 발송 분)
"""
import datetime as dt
import json
import os
import subprocess
import time
from html import escape as esc
from zoneinfo import ZoneInfo

import pandas as pd
import requests

# ───────── 종목 / 파라미터 ─────────
ALL_ASSETS = [  # name=표시명, cz=바이낸스 선물 심볼, yf=야후 대체 티커, stock=미국 주식 시간 적용 여부, mins=발송 분(KST)
    {"name": "SOXL", "cz": "SOXLUSDT", "yf": "SOXL", "stock": True, "mins": (7,)},
    {"name": "BTC", "cz": "BTCUSDT", "yf": "BTC-USD", "stock": False, "mins": (7, 22, 37, 52)},   # 15분마다
    {"name": "ETH", "cz": "ETHUSDT", "yf": "ETH-USD", "stock": False, "mins": (22, 52)},
    {"name": "UNI", "cz": "UNIUSDT", "yf": "UNI-USD", "stock": False, "mins": (22,)},
    {"name": "MORPHO", "cz": "MORPHOUSDT", "yf": "MORPHO-USD", "stock": False, "mins": (37,)},
    {"name": "NEAR", "cz": "NEARUSDT", "yf": "NEAR-USD", "stock": False, "mins": (37,)},
    {"name": "AVAX", "cz": "AVAXUSDT", "yf": "AVAX-USD", "stock": False, "mins": (52,)},
]
_only = os.getenv("ASSET", "")                      # (선택) 환경변수 ASSET=SOXL,BTC 로 일부만 실행
ASSETS = [a for a in ALL_ASSETS if not _only or a["name"] in _only.split(",")]
RSI_N, ATR_N, VOL_N, VWMA_N = 14, 14, 20, 20   # VWMA_N: 거래량가중이동평균 기간
PIVOT_W = 5        # 스윙 고/저점 좌우 봉 수
ZONE_ATR = 1.0     # 지지/저항 '근접' 기준 (해당 봉 ATR 배수)
RVOL_MIN = 1.2     # 거래량 배수 기준
BUY_RSI = 40       # 최근 6봉 RSI가 이 값 이하로 눌린 뒤 반등하면 매수 후보
SELL_RSI = 65      # 최근 6봉 RSI가 이 값 이상으로 과열된 뒤 꺾이면 매도 후보
BB_N, BB_K = 20, 2     # 볼린저밴드: 20봉, 표준편차 2배
MA_LENS = (20, 50, 200)   # 이동평균(EMA) 지지/저항에 쓸 기간

TG_TOKEN, TG_CHAT = os.getenv("TG_TOKEN"), os.getenv("TG_CHAT")
CZ_KEY = os.getenv("COINALYZE_KEY")
KST = ZoneInfo("Asia/Seoul")
STATE = os.getenv("STATE_FILE", "state.json")
DOCS = os.getenv("DOCS_DIR", "docs")
TFS = [("15분", "15m"), ("1시간", "1h"), ("4시간", "4h"), ("일봉", "1d"), ("주봉", "1w")]
SEC = {"15m": 900, "1h": 3600, "4h": 14400, "1d": 86400, "1w": 604800}
AGG = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
VOTE_TFS = ("15m", "1h", "4h")   # 종합 매수/매도 판단에 쓰는 시간대 (일봉·주봉은 표시만 하는 참고용)
MIN_BARS = 40      # 이 개수보다 봉이 적은 시간대는 지표가 불안정해서 제외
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


def prep(df):
    df = df.copy()
    df["rsi"] = rsi(df.Close)
    df["atr"] = atr(df)
    df["rvol"] = df.Volume / df.Volume.rolling(VOL_N).mean()
    df["vwma"] = (df.Close * df.Volume).rolling(VWMA_N).sum() / df.Volume.rolling(VWMA_N).sum()   # 거래량가중이동평균
    mid, sd = df.Close.rolling(BB_N).mean(), df.Close.rolling(BB_N).std(ddof=0)
    df["bb_up"], df["bb_lo"] = mid + BB_K * sd, mid - BB_K * sd
    df["bb_w"] = (df.bb_up - df.bb_lo) / mid                  # 밴드폭 (수축·확대)
    for n in MA_LENS:
        df[f"ema{n}"] = df.Close.ewm(span=n, adjust=False).mean()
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
CZ_IV = {"15m": "15min", "1h": "1hour", "4h": "4hour", "1d": "daily"}   # 주봉은 일봉을 묶어서 생성


def from_coinalyze():
    """{종목명: (타임프레임별 DataFrame, 출처)} — Coinalyze에 없는 종목은 결과에서 빠짐"""
    if not CZ_KEY:
        raise RuntimeError("COINALYZE_KEY 없음")
    h = {"api_key": CZ_KEY}
    mk = requests.get(f"{CZ}/future-markets", headers=h, timeout=20)
    mk.raise_for_status()
    markets = mk.json()
    names = {m["symbol"] for m in markets}
    syms = {}
    for a in ASSETS:
        sym = f"{a['cz']}_PERP.A"                      # .A = Binance 무기한 선물
        if sym not in names:
            c = [m["symbol"] for m in markets if m.get("symbol_on_exchange") == a["cz"]]
            sym = next((x for x in c if x.endswith(".A")), None)
        if sym:
            syms[a["name"]] = sym
        else:
            print(f"Coinalyze(바이낸스)에서 {a['cz']}를 못 찾음 → 야후로 대체", flush=True)
    if not syms:
        raise RuntimeError("Coinalyze에서 종목을 하나도 못 찾음")
    now, frames = int(time.time()), {n: {} for n in syms}
    for key, iv in CZ_IV.items():
        r = requests.get(f"{CZ}/ohlcv-history", headers=h, timeout=30,
                         params={"symbols": ",".join(syms.values()), "interval": iv,
                                 "from": now - (1600 if key == "1d" else 500) * SEC[key], "to": now})
        r.raise_for_status()
        by_sym = {x["symbol"]: x["history"] for x in r.json()}
        for n, sym in syms.items():
            if not by_sym.get(sym):
                frames[n] = None
                continue
            if frames[n] is None:
                continue
            df = pd.DataFrame(by_sym[sym]).rename(
                columns={"o": "Open", "h": "High", "l": "Low", "c": "Close", "v": "Volume"})
            df.index = pd.to_datetime(df.t, unit="s", utc=True)
            df = df[["Open", "High", "Low", "Close", "Volume"]].astype(float)
            # 상장 기간이 짧아 일봉이 부족하면(주봉 지표 불가) 야후 장기 일봉으로 대체
            frames[n][key] = None if (key == "1d" and len(df) < 300) else df
    return {a["name"]: (frames[a["name"]], f"Binance {a['cz']} via Coinalyze")
            for a in ASSETS if frames.get(a["name"])}


def from_yahoo(a):
    import yfinance as yf
    t = yf.Ticker(a["yf"])
    m15 = t.history(period="30d", interval="15m", prepost=a["stock"])
    h1 = t.history(period="180d", interval="1h", prepost=a["stock"])
    h4 = h1.resample("4h").agg(AGG).dropna()
    d1 = t.history(period="10y", interval="1d")
    return {"15m": m15, "1h": h1, "4h": h4, "1d": d1}, f"Yahoo {a['yf']}"


def weekly(d1):
    """일봉 → 주봉 (월요일 시작)"""
    return d1.resample("W-MON", label="left", closed="left").agg(AGG).dropna()


def finish(a, fr, src):
    """일봉이 없으면 야후로 채우고, 일봉으로 주봉 생성"""
    if fr.get("1d") is None:
        try:
            import yfinance as yf
            fr["1d"] = yf.Ticker(a["yf"]).history(period="10y", interval="1d")
            src += f" · 일·주봉은 Yahoo {a['yf']}"
        except Exception as e:
            print("일봉 수신 실패:", e, flush=True)
            fr.pop("1d", None)
    if fr.get("1d") is not None:
        fr["1w"] = weekly(fr["1d"])
    return fr, src


def load_all():
    """종목별 데이터. Coinalyze에 없거나 실패한 종목만 야후로 대체"""
    note = ""
    try:
        got = from_coinalyze()
    except Exception as e:
        print("Coinalyze 실패 → Yahoo로 대체:", e, flush=True)
        got, note = {}, f" ← Coinalyze 실패: {str(e)[:80]}"
    out = {}
    for a in ASSETS:
        if a["name"] in got:
            out[a["name"]] = finish(a, *got[a["name"]])
            continue
        try:
            fr, src = from_yahoo(a)
            out[a["name"]] = finish(a, fr, src + (note or " ← Coinalyze에 없음"))
        except Exception as e2:
            print(a["name"], "Yahoo도 실패:", e2, flush=True)
    return out


def closed(df, key):
    """진행 중인 마지막 봉이면 제외"""
    end = df.index[-1] + pd.Timedelta(seconds=SEC[key])
    return df.iloc[:-1] if end > pd.Timestamp.now(tz="UTC") else df


def us_open():
    n = dt.datetime.now(ZoneInfo("America/New_York"))
    return n.weekday() < 5 and dt.time(9, 30) <= n.time() <= dt.time(16, 0)


# ───────── 판정 ─────────
def judge(df):
    """확정봉 df 기준으로 매수/매도/중립 판정"""
    c, p = df.iloc[-1], df.iloc[-2]
    price = float(c.Close)
    sup, res = swing_levels(df.iloc[:-1])
    s = max([x for x in sup if x < price], default=None)
    r = min([x for x in res if x > price], default=None)
    s_tag = r_tag = "SW"                                   # SW=스윙 고저, E20/E50/E200=이동평균
    mas = [(float(c[f"ema{n}"]), f"E{n}") for n in MA_LENS] + [(float(c.vwma), "VW")]   # E=EMA, VW=VWMA
    ma_s = max((m for m in mas if m[0] < price), default=None)
    ma_r = min((m for m in mas if m[0] > price), default=None)
    if ma_s and (s is None or ma_s[0] > s):
        s, s_tag = ma_s
    if ma_r and (r is None or ma_r[0] < r):
        r, r_tag = ma_r
    tol = ZONE_ATR * float(c.atr)
    near_sup = s is not None and price - s <= tol
    near_res = r is not None and r - price <= tol
    vol_ok = bool(c.rvol >= RVOL_MIN)
    rmin, rmax = df.rsi.iloc[-6:].min(), df.rsi.iloc[-6:].max()

    raw_buy = rmin <= BUY_RSI and c.rsi > p.rsi and c.rsi < 55 and (near_sup or vol_ok)
    raw_sell = rmax >= SELL_RSI and c.rsi < p.rsi and c.rsi > 45 and (near_res or vol_ok)
    buy = raw_buy and c.Close > c.Open      # 양봉(확인봉)일 때만 매수
    sell = raw_sell and c.Close < c.Open    # 음봉(확인봉)일 때만 매도
    verdict = "BUY" if buy else "SELL" if sell else "NEUTRAL"

    why = [f"RSI {c.rsi:.0f}"]
    if raw_buy and not buy:
        why.append("매수 후보지만 보류(확인봉 부족)")
    if raw_sell and not sell:
        why.append("매도 후보지만 보류(확인봉 부족)")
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
    den = float(c.bb_up - c.bb_lo)
    pb = (price - float(c.bb_lo)) / den * 100 if den > 0 else None       # %B: 0=하단, 100=상단
    sqz = bool(pd.notna(c.bb_w) and c.bb_w <= df.bb_w.iloc[-120:].quantile(0.2))   # 최근 120봉 중 밴드폭 하위 20% = 수축
    bb_state = "--" if pb is None else "ABOVE" if pb > 100 else "BELOW" if pb < 0 else "UPPER" if pb >= 80 else "LOWER" if pb <= 20 else "MID"
    if bb_state in ("ABOVE", "UPPER"):
        why.append("볼린저 상단 " + ("이탈" if bb_state == "ABOVE" else "근접"))
    if bb_state in ("BELOW", "LOWER"):
        why.append("볼린저 하단 " + ("이탈" if bb_state == "BELOW" else "근접"))
    if sqz:
        why.append("밴드 수축")
    vw = num(c.vwma)
    return {
        "bb_up": num(c.bb_up), "bb_lo": num(c.bb_lo), "pb": num(pb, 0), "bw": num(c.bb_w * 100, 1), "bb_state": bb_state, "sqz": sqz,
        "vwma": vw, "vw_pos": None if vw is None else ("+" if price >= vw else "-"),
        "reason": " · ".join(why[1:]),
        "sup_tag": s_tag if s else "", "res_tag": r_tag if r else "",
        "verdict": verdict, "price": num(price), "rsi": num(c.rsi, 0), "rvol": num(c.rvol, 1),
        "sup": num(s), "res": num(r), "why": " · ".join(why),
        "bar": c.name.astimezone(KST).strftime("%m-%d %H:%M"),
    }


def today_stats(df15):
    """오늘 오전 9시(KST)부터의 누적 시세. 매일 9시에 새로 시작(리셋)"""
    n = dt.datetime.now(KST)
    start = n.replace(hour=9, minute=0, second=0, microsecond=0)
    if n < start:
        start -= dt.timedelta(days=1)
    d = df15[df15.index >= pd.Timestamp(start)]
    if d.empty:
        return None
    o, c = float(d.Open.iloc[0]), float(d.Close.iloc[-1])
    tp = (d.High + d.Low + d.Close) / 3                       # 대표가격
    cv, cpv = d.Volume.cumsum(), (tp * d.Volume).cumsum()
    vser = (cpv / cv.where(cv > 0)).fillna(tp)                # 오전 9시부터 누적 VWAP (거래량 0이면 대표가격)
    vwap = float(vser.iloc[-1])
    return {"since": start.strftime("%m-%d 09:00"), "open": num(o), "last": num(c),
            "high": num(d.High.max()), "low": num(d.Low.min()), "chg": num((c / o - 1) * 100),
            "vol": float(d.Volume.sum()), "series": [num(x) for x in d.Close.tolist()][-96:],
            "vwap": num(vwap), "vwap_dev": num((c / vwap - 1) * 100), "vseries": [num(x) for x in vser.tolist()][-96:]}


def log_hourly(a, h1, src):
    """마감된 1시간봉을 CSV에 누적 기록. 빠진 시간은 다음 실행에서 자동으로 채움"""
    path = os.path.join(DOCS, f"prices_{a['name']}.csv")
    b = closed(h1, "1h").copy()
    b.index = b.index.tz_convert(KST)
    exists = os.path.exists(path)
    old = pd.read_csv(path) if exists else pd.DataFrame()
    if len(old):
        b = b[b.index > pd.Timestamp(old["time"].iloc[-1], tz=KST)]
    else:
        b = b.tail(168)                       # 처음 만들 때는 최근 7일치부터
    if b.empty:
        return 0
    out = pd.DataFrame({"time": b.index.strftime("%Y-%m-%d %H:%M"), "open": b.Open.round(4).values,
                        "high": b.High.round(4).values, "low": b.Low.round(4).values,
                        "close": b.Close.round(4).values, "volume": b.Volume.round(2).values,
                        "src": "Binance" if src.startswith("Binance") else "Yahoo"})
    os.makedirs(DOCS, exist_ok=True)
    out.to_csv(path, mode="a", header=not exists or not len(old), index=False)
    return len(out)


def analyze(a, frames, source):
    tfs = []
    for n, k in TFS:
        df = frames.get(k)
        if df is None or len(df) < MIN_BARS:
            continue
        tfs.append({"name": n, "key": k, "ref": k not in VOTE_TFS, **judge(closed(prep(df), k))})
    voters = [t for t in tfs if not t["ref"]]      # 일봉·주봉(참고용)은 종합 판단에서 제외
    votes = [t["verdict"] for t in voters]
    need = len(voters) // 2 + 1                    # 과반이 같은 방향일 때만 종합 매수/매도
    overall = "BUY" if votes.count("BUY") >= need else "SELL" if votes.count("SELL") >= need else "MIXED"
    today = today_stats(frames["15m"])           # 진행 중인 봉까지 포함한 최신 가격
    return {"name": a["name"], "stock": a["stock"], "price": today["last"] if today else tfs[0]["price"],
            "today": today, "source": source,
            "overall": overall, "need": need, "tf": tfs}


def fp(p):
    return "-" if p is None else (f"{p:.0f}" if p >= 1000 else f"{p:.1f}" if p >= 100 else f"{p:.2f}")


def fv(v):
    return f"{v / 1e6:.2f}M" if v >= 1e6 else f"{v / 1e3:.1f}K" if v >= 1e3 else f"{v:.0f}"


def table(r):
    """고정폭(영문/숫자만) 표 — 텔레그램 <pre>에서 줄이 맞도록"""
    rows = [f"{'TF':<3} {'SIG':<4} {'RSI':>3} {'VWMA':<6} {'SUP':<9} {'RES':<9}"]
    for t in r["tf"]:
        sig = {"BUY": "BUY", "SELL": "SELL"}.get(t["verdict"], "--")
        rs = "-" if t["rsi"] is None else str(int(t["rsi"]))
        sup = fp(t["sup"]) + t["sup_tag"] if t["sup"] else "-"
        res = fp(t["res"]) + t["res_tag"] if t["res"] else "-"
        vw = fp(t["vwma"]) + t["vw_pos"] if t["vwma"] else "-"
        rows.append(f"{t['key'] + ('*' if t['ref'] else ''):<3} {sig:<4} {rs:>3} {vw:<6} {sup:<9} {res:<9}".rstrip())
    return "\n".join(rows)


def bb_table(r):
    rows = [f"{'TF':<3} {'%B':>3} {'BW%':>4} {'UPPER':<7} {'LOWER':<7} STATE"]
    for t in r["tf"]:
        pb = "-" if t["pb"] is None else str(int(t["pb"]))
        bw = "-" if t["bw"] is None else f"{t['bw']:.1f}"
        up = fp(t["bb_up"]) if t["bb_up"] else "-"
        lo = fp(t["bb_lo"]) if t["bb_lo"] else "-"
        rows.append(f"{t['key'] + ('*' if t['ref'] else ''):<3} {pb:>3} {bw:>4} {up:<7} {lo:<7} "
                    f"{t['bb_state']}{'+SQZ' if t['sqz'] else ''}".rstrip())
    return "\n".join(rows)


def report(r):
    head = [f"━━ {r['name']} ━━ ${fp(r['price'])}", f"출처: {r['source']}"]
    if r["stock"] and not us_open():
        head.append("🕒 미국장 마감 중 — 거래량 얇아 신뢰도 낮음")
    t0 = r.get("today")
    if t0:   # 오전 9시(KST)부터 누적, 매일 9시에 리셋
        head.append(f"📅 오늘 09시~ 누적 {t0['chg']:+.2f}% (시 {fp(t0['open'])} → 현 {fp(t0['last'])})")
        head.append(f"   고 {fp(t0['high'])} · 저 {fp(t0['low'])} · 거래량 {fv(t0['vol'])}")
        if t0.get("vwap") is not None:
            head.append(f"   VWAP {fp(t0['vwap'])} · 현재가 {abs(t0['vwap_dev']):.2f}% {'위' if t0['vwap_dev'] >= 0 else '아래'}")
    notes = [f"{ICON[t['verdict']]} {t['name']}{'(참고)' if t['ref'] else ''}: {t['reason']}" for t in r["tf"]
             if t["verdict"] != "NEUTRAL" or "보류" in t["reason"]]
    final = f"종합(15m·1h·4h): {ICON[r['overall']]}" + (f" · {r['need']}개 이상 일치 시 매수/매도" if r["overall"] == "MIXED" else "")
    parts = ["\n".join(esc(x) for x in head),
             "<pre>" + esc(table(r)) + "</pre>",
             esc("VWMA 뒤 +는 현재가가 VWMA 위, -는 아래 · SUP/RES 표기: E=EMA, VW=VWMA, SW=스윙 고저\n* 일·주봉은 참고용 (종합 판단은 15m·1h·4h만 사용)"),
             esc("볼린저밴드(20, 2σ): UPPER/LOWER=상단·하단 가격, %B 0=하단·100=상단, BW=밴드폭(%), SQZ=수축"),
             "<pre>" + esc(bb_table(r)) + "</pre>"]
    if notes:
        parts.append(esc("\n".join(notes)))
    parts.append(esc(final))
    return "\n".join(parts)


# ───────── 모바일 화면 (docs/index.html) ─────────
PAGE = r"""<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta name="apple-mobile-web-app-capable" content="yes"><title>1시간 리포트</title>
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
.tabs{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:10px}
.tabs button{flex:1 0 22%;padding:10px;border:0;border-radius:10px;background:var(--card);color:var(--mut);font-size:15px;font-weight:700}
.tabs button.on{background:#238636;color:#fff}
.tb{width:100%;border-collapse:collapse;font-size:14px}.tb th{color:var(--mut);font-weight:400;font-size:12px;text-align:left;padding:4px 2px}
.tb td{padding:8px 2px;border-top:1px solid #30363d}.tb small{color:var(--mut);margin-left:2px;font-size:11px}
</style></head><body><div id="app">불러오는 중…</div>
<script>
const V={BUY:["🟢 매수","var(--g)"],SELL:["🔴 매도","var(--r)"],NEUTRAL:["⚪ 중립","#8b949e"],MIXED:["⚪ 혼조","#8b949e"]};
const SG={BUY:"매수",SELL:"매도",NEUTRAL:"—",MIXED:"—"};
const fp=p=>p==null?"-":(p>=1000?String(Math.round(p)):p.toFixed(2));
const fv=v=>v>=1e6?(v/1e6).toFixed(2)+"M":v>=1e3?(v/1e3).toFixed(1)+"K":String(Math.round(v));
const spark=(s,up,v)=>{if(!s||s.length<2)return"";const all=v?s.concat(v):s,lo=Math.min(...all),hi=Math.max(...all),W=300,H=60,r=(hi-lo)||1;
  const pl=(arr,col,w,dash)=>`<polyline fill="none" stroke="${col}" stroke-width="${w}"${dash?' stroke-dasharray="4 3"':''} points="${arr.map((y,i)=>`${(i/(arr.length-1)*W).toFixed(1)},${(H-(y-lo)/r*H).toFixed(1)}`).join(" ")}"/>`;
  return `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:60px;margin:8px 0">${v?pl(v,"#d29922",1.5,true):""}${pl(s,up?"#3fb950":"#f85149",2,false)}</svg>`};
const bar=v=>`<div class="bar"><b style="left:30%"></b><b style="left:70%"></b><i style="left:calc(${v||0}% - 2px)"></i></div>`;
let D=null,sel=0;
function render(){
  const app=document.getElementById("app"),a=D.assets[sel],o=V[a.overall];
  const hs=D.history.filter(h=>!h.name||h.name===a.name);
  app.innerHTML=`
  <div class="tabs">${D.assets.length<2?"":D.assets.map((x,i)=>`<button class="${i==sel?"on":""}" onclick="sel=${i};render()">${x.name}</button>`).join("")}</div>
  <div class="card"><div class="mut">${a.name} · ${a.source}</div><h1>$${a.price.toLocaleString()}</h1>
    <span class="badge" style="background:${o[1]};margin-top:8px">종합 ${o[0]}</span><span class="mut" style="margin-left:6px">15분·1시간·4시간 기준</span>
    <div class="mut" style="margin-top:8px">업데이트 ${D.updated} · 1시간마다 갱신 · 확정봉 기준</div></div>
  ${a.today?`<div class="card"><div class="row"><b>오늘 누적 <span class="mut" style="font-weight:400">(${a.today.since} KST~, 매일 9시 리셋)</span></b><b style="color:${a.today.chg>=0?"var(--g)":"var(--r)"}">${a.today.chg>=0?"+":""}${a.today.chg}%</b></div>
    ${spark(a.today.series,a.today.chg>=0,a.today.vseries)}
    <div class="row"><span class="mut">시가 → 현재</span><b>${fp(a.today.open)} → ${fp(a.today.last)}</b></div>
    <div class="row"><span class="mut">고가 / 저가</span><b>${fp(a.today.high)} / ${fp(a.today.low)}</b></div>
    ${a.today.vwap!=null?`<div class="row"><span class="mut">VWAP (9시~, 점선)</span><b>${fp(a.today.vwap)} <small style="color:${a.today.vwap_dev>=0?"var(--g)":"var(--r)"}">현재가 ${a.today.vwap_dev>=0?"+":""}${a.today.vwap_dev}%</small></b></div>`:""}
    <div class="row"><span class="mut">누적 거래량</span><b>${fv(a.today.vol)}</b></div></div>`:""}
  <div class="card"><table class="tb"><tr><th>봉</th><th>신호</th><th>RSI</th><th>VWMA</th><th>지지</th><th>저항</th></tr>
  ${a.tf.map(t=>`<tr><td><b>${t.name}</b>${t.ref?"<small>참고</small>":""}</td><td style="color:${V[t.verdict][1]}">${SG[t.verdict]}</td><td>${t.rsi??"-"}</td><td>${fp(t.vwma)}<small style="color:${t.vw_pos=="+"?"#3fb950":"#f85149"}">${t.vw_pos=="+"?"▲":"▼"}</small></td><td>${fp(t.sup)}<small>${t.sup_tag}</small></td><td>${fp(t.res)}<small>${t.res_tag}</small></td></tr>`).join("")}</table>
  <div class="mut" style="margin-top:8px">VWMA ▲=현재가가 위 ▼=아래 · 지지/저항 E=EMA VW=VWMA SW=스윙 고저 · 일봉·주봉은 참고용(종합 판단 제외)</div></div>
  <div class="card"><b>볼린저밴드 <span class="mut" style="font-weight:400">(20, 2σ)</span></b>
  <table class="tb"><tr><th>봉</th><th>상단</th><th>하단</th><th>%B</th><th>폭</th><th>상태</th></tr>
  ${a.tf.map(t=>{const S={ABOVE:"상단 이탈",UPPER:"상단 근접",MID:"중간",LOWER:"하단 근접",BELOW:"하단 이탈"};const c=t.pb==null?"":(t.pb>=80?"var(--r)":t.pb<=20?"var(--g)":"");return `<tr><td><b>${t.name}</b></td><td>${fp(t.bb_up)}</td><td>${fp(t.bb_lo)}</td><td style="color:${c}">${t.pb??"-"}</td><td>${t.bw??"-"}%</td><td>${S[t.bb_state]||"-"}${t.sqz?' <small style="color:#d29922">수축</small>':""}</td></tr>`}).join("")}</table>
  <div class="mut" style="margin-top:8px">상단·하단=밴드 가격 · %B: 0=하단 밴드, 100=상단 밴드 · 상단 근접은 과열, 하단 근접은 과매도 참고 · 수축=밴드폭이 최근 120봉 중 하위 20%</div></div>
  ${a.tf.some(t=>t.verdict!="NEUTRAL"||t.reason.includes("보류"))?`<div class="card">${a.tf.filter(t=>t.verdict!="NEUTRAL"||t.reason.includes("보류")).map(t=>`<div style="font-size:13px;margin:4px 0">${V[t.verdict][0]} <b>${t.name}</b> ${t.reason}</div>`).join("")}</div>`:""}
  <div class="card"><div class="row"><b>시간별 가격 기록 <span class="mut" style="font-weight:400">(1시간봉 마감 기준)</span></b><a href="prices_${a.name}.csv" style="color:#58a6ff;font-size:12px">CSV</a></div>
  <table class="tb"><tr><th>시각(KST)</th><th>종가</th><th>시간 변동</th><th>거래량</th></tr>
  ${(HR[a.name]||[]).slice(-24).reverse().map(r=>{const o=+r[1],c=+r[4],q=(c/o-1)*100;return `<tr><td>${r[0].slice(5)}</td><td>${fp(c)}</td><td style="color:${q>=0?"var(--g)":"var(--r)"}">${q>=0?"+":""}${q.toFixed(2)}%</td><td>${fv(+r[5])}</td></tr>`}).join("")||'<tr><td colspan="4" class="mut">기록 없음</td></tr>'}</table>
  <div class="mut" style="margin-top:6px">시각은 1시간봉 시작 시각(KST), 종가는 그 시간 끝 가격 · 최근 24건 표시</div></div>
  <div class="card"><details><summary style="font-weight:700">최근 리포트</summary>${hs.length?hs.map(h=>`<div class="msg"><span class="mut">${h.t}</span>\n${h.msg}</div>`).join(""):'<div class="mut" style="padding-top:8px">아직 없음</div>'}</details></div>`;
}
let HR={};
const loadHr=async a=>{try{const rs=await fetch(`prices_${a.name}.csv?t=`+Date.now());if(!rs.ok)throw 0;HR[a.name]=(await rs.text()).trim().split("\n").slice(1).map(l=>l.split(","))}catch(e){HR[a.name]=[]}};
async function load(){
  try{D=await (await fetch("data.json?t="+Date.now())).json();await Promise.all(D.assets.map(loadHr));render()}
  catch(e){document.getElementById("app").textContent="데이터를 불러오지 못했어요. Actions를 한 번 실행했는지 확인하세요."}
}
load();setInterval(load,60000);
</script></body></html>"""


# ───────── 실행 ─────────
def token_for(a):
    """SOXL은 기본 봇, 코인은 BTC_TG_TOKEN(별도 봇)이 있으면 그 봇으로 전송"""
    return TG_TOKEN if a["stock"] else (os.getenv("BTC_TG_TOKEN") or TG_TOKEN)


def send(msg, token=None):
    """텔레그램 전송 → (시각, 성공여부). 토큰이 없으면 화면 출력만 하고 성공으로 처리"""
    token = token or TG_TOKEN
    stamp = dt.datetime.now(KST).strftime("%m-%d %H:%M")
    print(f"[{stamp} KST]\n{msg}\n", flush=True)
    if not (token and TG_CHAT):
        return stamp, True
    for attempt in range(2):
        try:
            r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                              data={"chat_id": TG_CHAT, "text": msg, "parse_mode": "HTML"}, timeout=15)
            if r.status_code == 200:
                return stamp, True
            print("텔레그램 응답 오류:", r.status_code, r.text[:200], flush=True)
            if r.status_code == 429 and attempt == 0:          # 너무 빠른 전송 → 잠깐 기다렸다가 1회 재시도
                try:
                    wait = int(r.json()["parameters"]["retry_after"])
                except Exception:
                    wait = 5
                time.sleep(min(wait, 30))
                continue
            return stamp, False
        except Exception as e:
            print("텔레그램 전송 오류:", e, flush=True)
            return stamp, False
    return stamp, False


def due_label(a, n):
    """종목의 가장 최근에 지나간 발송 기준시각 (mins 중 최신)"""
    marks = []
    for m_ in a["mins"]:
        t = n.replace(minute=m_, second=0, microsecond=0)
        marks.append(t if n >= t else t - dt.timedelta(hours=1))
    return max(marks).strftime("%m-%d %H:%M")


def run_once(force=False):
    """한 번 확인: 데이터 갱신·가격 기록·화면 갱신, 종목별로 보낼 때가 됐으면 전송(force=전체 즉시 전송).
    전송 실패가 있으면 False"""
    state = json.load(open(STATE)) if os.path.exists(STATE) else {}
    lm = state.get("last_mark")
    lm = lm if isinstance(lm, dict) else ({"SOXL": lm} if isinstance(lm, str) else {})
    data = load_all()
    results = []
    for a in ASSETS:
        if a["name"] in data:
            try:
                results.append(analyze(a, *data[a["name"]]))
            except Exception as e:
                print(f"[{a['name']}] 분석 실패:", e, flush=True)
    if not results:
        raise RuntimeError("모든 종목 데이터 수신 실패")
    n = dt.datetime.now(KST)
    now = n.strftime("%m-%d %H:%M KST")
    by_name = {a["name"]: a for a in ASSETS}
    for r in results:                          # 매시간 가격 기록 (1시간봉 시가·고가·저가·종가·거래량)
        a = by_name[r["name"]]
        try:
            log_hourly(a, data[a["name"]][0]["1h"], data[a["name"]][1])
        except Exception as e:
            print(f"[{a['name']}] 가격 기록 실패:", e, flush=True)

    history, sent_ok, first = state.get("history", []), True, True
    for r in results:
        a = by_name[r["name"]]
        label = due_label(a, n)
        if force or lm.get(a["name"]) != label:   # 이번 기준시각 리포트를 아직 못 보냈으면 전송 (실패하면 기록 안 함)
            if not first:
                time.sleep(1.1)                    # 텔레그램 전송 간격 (연속 전송 제한 방지)
            first = False
            msg = f"⏰ {a['name']} 1시간 리포트 ({now})\n\n" + report(r)
            stamp, ok = send(msg, token_for(a))
            if ok:
                history.insert(0, {"t": stamp, "name": a["name"], "msg": msg})
                if not force:
                    lm[a["name"]] = label
            else:
                sent_ok = False
    state["last_mark"], state["history"] = lm, history[:40]

    os.makedirs(DOCS, exist_ok=True)
    with open(os.path.join(DOCS, "data.json"), "w", encoding="utf-8") as f:
        json.dump({"updated": now, "assets": results, "history": state["history"]}, f, ensure_ascii=False)
    with open(os.path.join(DOCS, "index.html"), "w", encoding="utf-8") as f:
        f.write(PAGE)
    with open(STATE, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False)
    return sent_ok


# ───────── 상시 실행(루프) 모드: GitHub Actions 한 번 실행이 약 5시간 30분 동안 계속 확인 ─────────
WAKE_MINUTES = sorted({m for a in ALL_ASSETS for m in a["mins"]})   # 종목별 발송 분 전부 (기본 7·22·37·52)


def git_save():
    """변경분을 저장소에 커밋·푸시 (충돌 시 재시도)"""
    def sh(*cmd):
        return subprocess.run(cmd, capture_output=True, text=True)
    sh("git", "add", "-A")
    if sh("git", "diff", "--cached", "--quiet").returncode == 0:
        return
    sh("git", "commit", "-m", "update")
    for _ in range(3):
        if sh("git", "pull", "--rebase", "-q").returncode == 0 and sh("git", "push", "-q").returncode == 0:
            return
        time.sleep(5)
    print("git push 실패 (다음 저장 때 재시도)", flush=True)


def sleep_until_next_wake(end):
    n = dt.datetime.now(KST)
    nxt = min(t for k in (0, 1) for m in WAKE_MINUTES
              for t in [n.replace(minute=m, second=5, microsecond=0) + dt.timedelta(hours=k)] if t > n)
    while True:
        left = min((nxt - dt.datetime.now(KST)).total_seconds(), end - time.time())
        if left <= 0:
            return
        time.sleep(min(left, 30))


def loop(minutes):
    end = time.time() + minutes * 60
    while True:
        for attempt in range(3):              # 데이터·전송 실패 시 1분 간격으로 재시도
            try:
                if run_once():
                    break
            except Exception as e:
                print("오류:", e, flush=True)
            if attempt < 2:
                time.sleep(60)
        git_save()
        if time.time() >= end:
            return
        sleep_until_next_wake(end)
        if time.time() >= end:
            return


def main():
    force = os.getenv("FORCE") == "true"   # 테스트/바탕화면 버튼: 시각·중복 무시하고 전체 종목 즉시 전송
    loop_min = float(os.getenv("LOOP_MIN") or 0)
    if loop_min > 0:
        loop(loop_min)
    else:
        run_once(force)


if __name__ == "__main__":
    main()
