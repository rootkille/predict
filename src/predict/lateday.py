"""The 3:30 PM signal: PAPER ONLY. It is never an instruction and never an order.

At 15:30 ET a blend of four models calls the last half hour. On past data,
selling a small same-day credit spread in that direction made about $8 a trade
at 2c of slippage a leg, $4 at 4c, and nothing in the newer half at 4c. So it
is recorded here against REAL bid and ask quotes until the record settles it.

Two versions are recorded side by side, at the same quotes: the blend on prices
only, and the same blend adjusted for option activity (optionflow.py).

The model file is written by scripts/train_lateday.py. Reading it needs numpy
and pandas only.
"""
from __future__ import annotations

import json
import math
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from . import atomicio, config

ET = ZoneInfo("America/New_York")
MODEL_FILE = Path(__file__).with_name("lateday_model.json")
BOOK_FILE = config.DATA_DIR / "lateday.json"
SYMBOLS = ["SPY", "QQQ", "IWM", "TLT", "HYG", "GLD", "SMH", "XLF", "UUP", "EEM"]
T = 930                                   # 15:30, in minutes after midnight
WINDOW = (T + 1, T + 11)                  # recorded from 15:31, never after 15:40
GRADE_FROM = 980                          # 16:20, when the official close is out
CONFIDENCE, DISTANCE, WIDTH = 0.05, 0.5, 3.0   # as tested; changing one resets the evidence
FEE_USD = 1.30                            # $0.65 a leg; held to expiry, so paid once
MARKETS = ("SPY", "^XSP")
NEED = 100                                # graded trades before the record means anything


# ---------------------------------------------------------------- inputs
def features(bars: dict, vix: pd.Series, fill: bool = False) -> pd.DataFrame:
    """One row per full session, from 15-minute bars that ended by 15:30.

    Training and live use share this function, so they cannot drift apart. The
    last row may be today: nothing in it looks past 15:30. `fill`
    is for live use: a quiet fund with no trade in the last bar keeps its last
    price. Training drops those days instead."""
    def grid(s, col):
        d = bars[s]
        f = pd.DataFrame({"d": d.index.date, "m": d.index.hour * 60 + d.index.minute,
                          "x": d[col].values})
        return f.pivot_table(index="d", columns="m", values="x").reindex(
            columns=range(240, 1200, 15))

    C = {s: grid(s, "c") for s in SYMBOLS}
    op_, V, H, L = grid("SPY", "o"), grid("SPY", "v"), grid("SPY", "h"), grid("SPY", "l")
    lg = np.log
    full = (C["SPY"][945].notna() & op_[570].notna()
            & V.loc[:, 780:945].notna().all(axis=1) & (V[945] > 1e5))
    days = [d for d in C["SPY"].index if full[d]]
    last = C["SPY"].index[-1]
    if not full[last] and pd.notna(C["SPY"].at[last, 915]) and pd.notna(op_.at[last, 570]):
        days.append(last)
    C = {s: x.reindex(days) for s, x in C.items()}
    op_, V, H, L = (x.reindex(days) for x in (op_, V, H, L))

    def px(s, m):                         # last price before minute m
        return C[s].loc[:, :m - 1].ffill(axis=1).iloc[:, -1]

    close = {s: lg(px(s, 960) if fill else C[s][945]) for s in SYMBOLS}
    close["SPY"] = lg(C["SPY"][945])
    op, now = lg(op_[570]), {s: lg(px(s, T)) for s in SYMBOLS}
    spy = close["SPY"]
    r = spy.diff()
    vol = r.rolling(20).std().shift(1)
    F = {}
    for s in SYMBOLS:
        F[s + "_gap"] = now[s] - close[s].shift(1)
        F[s + "_r1"] = close[s].diff().shift(1)
        if s in ("SPY", "QQQ", "TLT", "HYG"):
            F[s + "_r5"] = close[s].diff(5).shift(1)
            F[s + "_r20"] = close[s].diff(20).shift(1)
    F["on"] = op - spy.shift(1)
    F["pre_late"] = now["SPY"] - lg(px("SPY", T - 90))
    F["sess"] = now["SPY"] - op
    F["first"] = lg(px("SPY", 585)) - op
    v, p = V.loc[:, 570:T - 1], C["SPY"].loc[:, 570:T - 1]
    hi, lo = lg(H.loc[:, 570:T - 1].max(axis=1)), lg(L.loc[:, 570:T - 1].min(axis=1))
    F["pos"] = (now["SPY"] - lo) / (hi - lo + 1e-6) - .5
    F["rng"] = (hi - lo) / vol
    tot = v.sum(axis=1)
    F["relv"] = lg(tot / tot.rolling(20).mean().shift(1))
    F["vwap"] = now["SPY"] - lg((v * p).sum(axis=1) / tot)
    F["lasthr"] = (spy - lg(px("SPY", 900))).shift(1)
    F["prevsess"] = (spy - op).shift(1)
    F = pd.DataFrame(F)
    for k in F:
        if k not in ("pos", "rng", "relv"):
            F[k] = F[k] / vol
    c = spy.shift(1)
    F["sma50"] = (c - c.rolling(50).mean()) / vol / 7
    F["sma200"] = (c - c.rolling(200).mean()) / vol / 14
    x = lg(vix.reindex(days).ffill())
    F["vix"], F["dvix"] = x.shift(1), x.diff().shift(1)
    F["vix20"] = (x - lg(np.exp(x).rolling(20).mean())).shift(1)
    F["vrp"] = (x - lg(1600 * r.rolling(20).std())).shift(1)
    dt = pd.DatetimeIndex(days)
    for k in (0, 4):
        F[f"dow{k}"] = (dt.day_of_week == k) * 1.0
    F["tom"] = ((dt.day >= 28) | (dt.day <= 3)) * 1.0
    return F


# ---------------------------------------------------------------- the blend
@lru_cache(maxsize=1)
def model() -> dict:
    return json.loads(MODEL_FILE.read_text())


def _leaf(t: dict, x) -> float:
    n = 0
    while t["l"][n] >= 0:
        n = t["l"][n] if x[t["f"][n]] <= t["t"][n] else t["r"][n]
    return t["v"][n]


def predict(row: pd.Series, m: dict | None = None) -> float:
    """Chance the last half hour ends higher: the plain average of four models."""
    m = m or model()
    x = row[m["features"]].to_numpy(float)
    if not np.isfinite(x).all():
        bad = [k for k, v in zip(m["features"], x) if not math.isfinite(v)]
        raise ValueError(f"missing inputs: {', '.join(bad)}")
    x = np.clip((x - np.array(m["mean"])) / np.array(m["scale"]), -4, 4)
    sig = lambda z: 1 / (1 + math.exp(-z))  # noqa: E731
    logit = sig(float(x @ np.array(m["logit"]["w"])) + m["logit"]["b"])
    ridge = 0.5 * math.erfc(-(float(x @ np.array(m["ridge"]["w"])) + m["ridge"]["b"])
                            / m["ridge"]["sd"] / math.sqrt(2))
    boost = sig(m["boost"]["b"] + sum(_leaf(t, x) for t in m["boost"]["trees"]))
    xs = x.astype(np.float32)
    trees = sum(_leaf(t, xs) for t in m["trees"]) / len(m["trees"])
    return (logit + ridge + boost + trees) / 4


# ---------------------------------------------------------------- today
def _alpaca_bars(symbol: str, start: datetime, end: datetime) -> pd.DataFrame:
    """15-minute bars from the source the models were trained on."""
    rows, token = [], None
    while True:
        q = {"timeframe": "15Min", "start": start.isoformat(), "end": end.isoformat(),
             "limit": 10000, "adjustment": "all", "feed": "sip"}
        if token:
            q["page_token"] = token
        req = urllib.request.Request(
            f"https://data.alpaca.markets/v2/stocks/{symbol}/bars?" + urllib.parse.urlencode(q),
            headers={"APCA-API-KEY-ID": config.ALPACA_KEY_ID,
                     "APCA-API-SECRET-KEY": config.ALPACA_SECRET_KEY})
        with urllib.request.urlopen(req, timeout=20) as r:
            d = json.loads(r.read())
        rows += d.get("bars") or []
        token = d.get("next_page_token")
        if not token:
            break
    f = pd.DataFrame(rows)
    f.index = pd.to_datetime(f["t"], utc=True).dt.tz_convert(ET)
    return f[["o", "h", "l", "c", "v"]]


def _yahoo_bars(symbol: str) -> pd.DataFrame:
    import yfinance as yf
    h = yf.Ticker(symbol).history(period="1d", interval="15m", prepost=True, auto_adjust=False)
    h.index = h.index.tz_convert(ET)
    return h.rename(columns={"Open": "o", "High": "h", "Low": "l", "Close": "c",
                             "Volume": "v"})[["o", "h", "l", "c", "v"]]


def join(old: pd.DataFrame, new: pd.DataFrame, ready: datetime) -> pd.DataFrame:
    """Alpaca up to `ready`, then Yahoo. Yahoo alone was not close enough: its
    volume was nearly three times too high on some days."""
    old = old[old.index + timedelta(minutes=15) <= ready]
    return pd.concat([old, new[new.index > old.index[-1]]])


def live_inputs(now: datetime) -> tuple[dict, pd.Series]:
    if not (config.ALPACA_KEY_ID and config.ALPACA_SECRET_KEY):
        raise ValueError("needs the Alpaca keys in .env")
    import yfinance as yf
    ready = now - timedelta(minutes=16)      # the free plan holds back 15 minutes

    def one(s):
        # 200 sessions are only needed for SPY; the rest look back 20
        old = _alpaca_bars(s, now - timedelta(days=330 if s == "SPY" else 60), ready)
        b = join(old, _yahoo_bars(s), ready)
        # a market that stopped updating would read as one that stopped moving
        done = b[b.index < now.replace(hour=15, minute=30, second=0, microsecond=0)]
        late = (now.replace(hour=15, minute=15, second=0, microsecond=0)
                - done.index[-1]).total_seconds() / 60
        if late > (0 if s == "SPY" else 30):
            raise ValueError(f"{s} prices stop at {done.index[-1]:%H:%M}")
        return s, b

    with ThreadPoolExecutor(4) as ex:
        bars = dict(ex.map(one, SYMBOLS))
    h = yf.Ticker("^VIX").history(period="6mo", auto_adjust=False)["Close"].dropna()
    return bars, pd.Series(h.values, index=[t.date() for t in h.index])


def spread(symbol: str, spot: float, up: bool, sigma_pct: float, chain: dict | None,
           today: str) -> dict:
    """The tested spread at prices that could really be had: sell at the bid,
    buy at the ask."""
    from . import data
    z = DISTANCE * sigma_pct / 100 * math.sqrt((960 - T) / 390) * spot
    side = "put" if up else "call"
    short = math.floor(spot - z) if up else math.ceil(spot + z)
    long_ = short - WIDTH if up else short + WIDTH
    out = {"symbol": symbol, "spot": round(spot, 2), "side": side,
           "short": float(short), "long": float(long_), "status": "no quote"}
    if not chain or chain.get("expiry") != today:
        return out
    a, b = data.chain_row_for(chain, short, side), data.chain_row_for(chain, long_, side)
    if not a or not b or not a.get("bid") or not b.get("ask"):
        return out
    credit = float(a["bid"]) - float(b["ask"])
    out.update(credit=round(credit, 2), quoted_at=chain.get("fetched_at"),
               mid_credit=round((float(a["bid"]) + float(a.get("ask") or a["bid"])) / 2
                                - (float(b.get("bid") or 0) + float(b["ask"])) / 2, 3),
               max_loss_usd=round((WIDTH - credit) * 100 + FEE_USD, 2),
               status="open" if credit > 0 else "no credit")
    return out


def call_of(p: float) -> str:
    return "none" if abs(p - .5) < CONFIDENCE else "up" if p > .5 else "down"


def record(now: datetime | None = None) -> dict | None:
    """Write today's call. Once a day, only inside the window, full days only."""
    from . import data, optionflow, ranges, ticket
    now = now or datetime.now(ET)
    d, minute = now.date(), now.hour * 60 + now.minute
    if not config.is_trading_day(d) or config.session_close_min(d) != 960 \
            or not WINDOW[0] <= minute < WINDOW[1]:
        return None
    if any(r["date"] == d.isoformat() for r in book()):
        return None
    row = {"date": d.isoformat(), "made_at": now.isoformat(timespec="seconds"), "trades": []}
    quotes: dict = {}

    def trades(p, spy, sigma):
        out = []
        for s in MARKETS if call_of(p) != "none" else ():
            if s not in quotes:            # both versions trade at the same prices
                spot = spy if s == "SPY" else ticket._live_spot(s, None, now)[0]
                quotes[s] = spot, data.fetch_chain_slice(s, spot, 8.0) if spot else None
            spot, chain = quotes[s]
            if spot:
                out.append(spread(s, spot, p > .5, sigma, chain, d.isoformat()))
        return out

    ex = ThreadPoolExecutor(1)
    try:
        bars, vix = live_inputs(now)
        f = features(bars, vix, fill=True)
        if f.index[-1] != d:
            raise ValueError("today's prices are incomplete")
        p = predict(f.iloc[-1])
        sigma = ranges.day_sigma_pct(d)
        if not sigma:
            raise ValueError("no recent VIX1D close")
        spy = float(bars["SPY"]["c"].iloc[-1])
        row.update(prob_up=round(p, 4), spy=round(spy, 2), model=model()["trained_through"],
                   call=call_of(p), trades=trades(p, spy, sigma))
        # second, and only once the first is priced: neither its failure nor its
        # share of Alpaca's 200 calls a minute may cost the first version
        try:
            q = optionflow.predict(ex.submit(optionflow.live_inputs, now).result(timeout=90), p)
            row["options"] = {"prob_up": round(q, 4), "call": call_of(q),
                              "model": optionflow.model()["trained_through"],
                              "trades": trades(q, spy, sigma)}
        except Exception as e:
            row["options"] = {"call": "error", "trades": [],
                              "error": f"{type(e).__name__}: {e}"[:200]}
    except Exception as e:
        row.update(call="error", error=f"{type(e).__name__}: {e}"[:200])
    finally:
        ex.shutdown(wait=False, cancel_futures=True)
    _add(row)
    return row


# ---------------------------------------------------------------- the book
def book() -> list[dict]:
    b = atomicio.read_json_or_default(BOOK_FILE, [])
    return b if isinstance(b, list) else []


def _add(row: dict) -> None:
    def put(b):
        b = b if isinstance(b, list) else []
        return b if any(r["date"] == row["date"] for r in b) else b + [row]
    atomicio.update_json(BOOK_FILE, put, [])


def settle(t: dict, close: float) -> dict:
    lost = (t["short"] - close) if t["side"] == "put" else (close - t["short"])
    lost = min(max(lost, 0.0), WIDTH)
    return {**t, "status": "closed", "close": round(close, 2),
            "pnl_usd": round((t["credit"] - lost) * 100 - FEE_USD, 2)}


def grade(now: datetime | None = None) -> int:
    """Settle finished days, and write down a day that was never recorded."""
    from . import scoring
    now = now or datetime.now(ET)
    today, minute = now.date(), now.hour * 60 + now.minute
    rows = book()
    # nothing can be missed before the record has begun
    if rows and minute >= GRADE_FROM and config.is_trading_day(today) \
            and config.session_close_min(today) == 960 \
            and not any(r["date"] == today.isoformat() for r in rows):
        _add({"date": today.isoformat(), "call": "missed", "trades": []})
        rows = book()
    done, cache = {}, {}

    def close_of(sym, day):
        if (sym, day) not in cache:
            bell = datetime.fromisoformat(day).replace(hour=16, tzinfo=ET)
            cache[sym, day] = scoring._daily_close(sym, bell) or scoring.actual_price_at(sym, bell)[0]
        return cache[sym, day]

    for r in rows:
        if r["date"] > today.isoformat() or (r["date"] == today.isoformat() and minute < GRADE_FROM):
            continue
        new = dict(r)
        if r.get("prob_up") is not None and r.get("spy_close") is None:
            c = close_of("SPY", r["date"])
            if c:
                new["spy_close"] = c

        def settled(ts, day=r["date"]):
            return [settle(t, close_of(t["symbol"], day))
                    if t["status"] == "open" and close_of(t["symbol"], day) else t for t in ts]

        new["trades"] = settled(r["trades"])
        if r.get("options"):
            new["options"] = {**r["options"], "trades": settled(r["options"]["trades"])}
        if new != r:
            done[r["date"]] = new
    if done:
        atomicio.update_json(BOOK_FILE, lambda b: [done.get(r["date"], r) for r in b], [])
    return len(done)


def _score(rows: list[dict]) -> list[dict]:
    out = []
    for s in MARKETS:
        x = [t["pnl_usd"] for r in rows for t in r["trades"]
             if t["symbol"] == s and t["status"] == "closed"]
        n = len(x)
        m = {"symbol": s, "n": n, "label": "Not proven"}
        if n:
            avg = sum(x) / n
            m.update(wins=sum(v > 0 for v in x), total_usd=round(sum(x), 2),
                     avg_usd=round(avg, 2), worst_usd=min(x))
            if n >= NEED:
                sd = float(np.std(x, ddof=1))
                m["label"] = ("Promising" if sd and avg / sd * math.sqrt(n) >= 2
                              else "Did not work" if avg <= 0 else "Not proven")
        out.append(m)
    return out


def summary(now: datetime | None = None) -> dict:
    now = now or datetime.now(ET)
    rows = book()
    out = {"today": next((r for r in rows if r["date"] == now.date().isoformat()), None),
           "days": sum(r["call"] in ("up", "down", "none") for r in rows),
           "missed": sum(r["call"] in ("missed", "error") for r in rows),
           "need": NEED, "markets": _score(rows),
           "options": _score([r["options"] for r in rows if r.get("options")])}
    return out
