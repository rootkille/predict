"""Same-day SPY option activity, added to the 3:30 PM blend. PAPER ONLY.

On 487 days it had not seen, this raised the blend from 50.7% to 55% right.
Luck alone would do that about 4 times in 100, so it is recorded beside the
blend, never instead of it. Written by scripts/train_optionflow.py.

Inputs stop at 15:15 because Alpaca's free plan holds back 15 minutes. That is
also the version that tested best.
"""
from __future__ import annotations

import json
import math
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

MODEL_FILE = Path(__file__).with_name("optionflow_model.json")
CUT = 915                                 # 15:15, in minutes after midnight
NEAR = 6                                  # dollars either side of the price at CUT
LOOKBACK = 20                             # sessions that define "usual"


# ---------------------------------------------------------------- inputs
def day_inputs(d: pd.DataFrame, s: float, cut: int = CUT) -> dict | None:
    """One day's inputs from 15-minute bars: side, strike, m (start minute), o,
    c, v. `s` is the SPY price at `cut`. Strikes are chosen around THAT price;
    choosing them around the day's range would give away where it went."""
    if not s > 0 or d.empty:
        return None
    x = d[(d.m >= 570) & (d.m < cut) & ((d.strike - s).abs() <= NEAR)]
    if x.empty:
        return None
    c, p = x[x.side == "C"], x[x.side == "P"]
    late = x[x.m >= cut - 30]
    last = x[x.m >= cut - 15].pivot_table(index="strike", columns="side", values="c", aggfunc="last")
    if not {"C", "P"} <= set(last) or len(last.dropna()) < 3:
        return None
    both = last.dropna()
    near = both.iloc[np.argsort(abs(both.index - s))[:3]]

    def vol(z):
        return np.log(z.v.sum() + 50)

    def cash(z):
        return np.log((z.v * z.c).sum() + 50)

    def price(side, k):
        q = last[side].dropna()
        return np.interp(k, q.index, q.values)

    flow = np.sign(x.c - x.o) * x.v * np.where(x.side == "C", 1, -1)
    return {"calls_vs_puts": vol(c) - vol(p), "cash_calls_vs_puts": cash(c) - cash(p),
            "otm_calls_vs_puts": vol(c[c.strike > s]) - vol(p[p.strike < s]),
            "late_calls_vs_puts": vol(late[late.side == "C"]) - vol(late[late.side == "P"]),
            "flow": flow.sum() / x.v.sum(),
            "skew": np.log((price("P", s - 3) + .02) / (price("C", s + 3) + .02)),
            "straddle": np.log((near.C + near.P - abs(near.index - s)).clip(lower=.01).mean() / s),
            "parity": ((near.C - near.P + near.index) / s - 1).median() * 1e4,
            "volume_centre": np.average(x.strike, weights=x.v) - s,
            "busiest_strike": x.groupby("strike").v.sum().idxmax() - s,
            "volume": np.log(x.v.sum())}


def against_usual(X: pd.DataFrame) -> pd.DataFrame:
    """Add what is unusual for this time of day. One row a day, oldest first."""
    X = X.copy()
    past = X.rolling(LOOKBACK, min_periods=10).mean().shift(1)
    for k in ("calls_vs_puts", "skew", "straddle", "volume"):
        X[k + "_vs_usual"] = X[k] - past[k]
    X["calls_vs_puts_yday"] = X.calls_vs_puts.shift(1)
    return X.drop(columns="volume")


# ---------------------------------------------------------------- the model
@lru_cache(maxsize=1)
def model() -> dict:
    return json.loads(MODEL_FILE.read_text())


def predict(row: pd.Series, blend: float, m: dict | None = None) -> float:
    """The blend's chance of rising, adjusted for option activity."""
    from .lateday import _leaf
    m = m or model()
    row = pd.concat([row, pd.Series({"blend": math.log(blend / (1 - blend))})])
    x = row[m["features"]].to_numpy(float)
    if not np.isfinite(x).all():
        bad = [k for k, v in zip(m["features"], x) if not math.isfinite(v)]
        raise ValueError(f"missing option inputs: {', '.join(bad)}")
    x = np.clip((x - np.array(m["mean"])) / np.array(m["scale"]), -3, 3)
    logit = 1 / (1 + math.exp(-float(x @ np.array(m["logit"]["w"])) - m["logit"]["b"]))
    xs = x.astype(np.float32)
    return (logit + sum(_leaf(t, xs) for t in m["trees"]) / len(m["trees"])) / 2


# ---------------------------------------------------------------- today
def _bars(path: str, **q) -> dict:
    out: dict = {}
    while True:
        req = urllib.request.Request(
            f"https://data.alpaca.markets{path}?" + urllib.parse.urlencode(q),
            headers={"APCA-API-KEY-ID": config.ALPACA_KEY_ID,
                     "APCA-API-SECRET-KEY": config.ALPACA_SECRET_KEY})
        for wait in (3, 10, 25, None):     # 200 calls a minute on the free plan
            try:
                with urllib.request.urlopen(req, timeout=15) as r:
                    d = json.loads(r.read())
                break
            except urllib.error.HTTPError as e:
                if wait is None or (e.code != 429 and e.code < 500):
                    raise
            except OSError:
                if wait is None:
                    raise
            time.sleep(wait)
        for k, v in (d.get("bars") or {}).items():
            out.setdefault(k, []).extend(v)
        if not d.get("next_page_token"):
            return out
        q["page_token"] = d["next_page_token"]


def _minutes(t: pd.Series) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(t, utc=True)).tz_convert("America/New_York")


def _option_day(d: date, s: float) -> dict | None:
    from .lateday import ET
    names = [f"SPY{d:%y%m%d}{side}{k * 1000:08d}" for side in "CP"
             for k in range(math.ceil(s - NEAR), math.floor(s + NEAR) + 1)]
    end = datetime(d.year, d.month, d.day, CUT // 60, CUT % 60, tzinfo=ET)
    got = _bars("/v1beta1/options/bars", symbols=",".join(names), timeframe="15Min",
                start=d.isoformat(), end=end.isoformat(), limit=10000)
    f = pd.DataFrame([(k[9], int(k[10:]) / 1000, b["t"], b["o"], b["c"], b["v"])
                      for k, bars in got.items() for b in bars],
                     columns=["side", "strike", "t", "o", "c", "v"])
    if f.empty:
        return None
    t = _minutes(f.t)
    f["m"] = t.hour * 60 + t.minute
    return day_inputs(f, s)


def live_inputs(now: datetime) -> pd.Series:
    """Today's row. The sessions before it are fetched too, to know what is usual."""
    # option strikes are set on real prices, so these are not dividend-adjusted
    ready = now - timedelta(minutes=16)
    got = _bars("/v2/stocks/bars", symbols="SPY", timeframe="15Min", adjustment="raw", feed="sip",
                start=(now - timedelta(days=45)).isoformat(), end=ready.isoformat(), limit=10000)
    b = pd.DataFrame(got.get("SPY") or [])
    if b.empty:
        raise ValueError("no SPY prices for the option inputs")
    t = _minutes(b.t)
    b["d"], b["m"] = t.date, t.hour * 60 + t.minute
    today = now.date()
    n = b[(b.m >= 570) & (b.m < 960)].groupby("d").size()
    spot = b[b.m < CUT].groupby("d").c.last()
    if today not in n.index or not ((b.d == today) & (b.m == CUT - 15)).any():
        raise ValueError("SPY prices stop before 15:15")
    days = [d for d in n.index if d < today and n[d] >= 20][-(LOOKBACK + 4):] + [today]   # half days give no row
    with ThreadPoolExecutor(4) as ex:
        rows = dict(zip(days, ex.map(lambda d: _option_day(d, float(spot[d])), days)))
    if rows[today] is None:
        raise ValueError("too few option trades just before 15:15")
    X = pd.DataFrame({d: r for d, r in rows.items() if r}).T
    if len(X) < 11:
        raise ValueError("not enough past option days to know what is usual")
    return against_usual(X).iloc[-1]
