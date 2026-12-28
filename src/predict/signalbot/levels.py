"""Daily levels — spec §4.

opening_range (default): PUT level = low of 09:30-10:00, CALL level = the high
of the same window. manual: the configured levels.

The spec is careful to say the opening range is "a proposal so the bot can run
without hand-entered levels. It is not how the Dec 28 levels were chosen." That
caveat is worth keeping visible in the code: the default is a convenience, not
a claim that the opening range is where the levels ought to be.
"""
from __future__ import annotations

import math
from datetime import time


def opening_range(bars, start: str = "09:30", minutes: int = 30) -> dict:
    """Low and high of the candles inside the opening window.

    `bars` is an iterable of candles — 5-minute bars per spec §2, though the
    window is defined by clock time so 1-minute bars work too and give a tighter
    range. A bar counts if it STARTS inside the window, which is how a 09:55
    five-minute candle (covering 09:55-10:00) belongs to the range and a 10:00
    one does not.

    Two bar shapes are accepted, because the repo already produces both: the
    full (ts, open, high, low, close) that rules.evaluate takes, and the
    (ts, low, high) triple that quality.minute_bars flattens to. Reading index
    1 as the low when it is actually the open would silently widen the range on
    every gap-up candle, so the shape is detected rather than assumed.

    Returns empty-ish values when the window has no bars: an empty range is
    not a level, and rules.py refuses to trade on one rather than treating a
    missing low as zero.
    """
    sh, sm = (int(x) for x in start.split(":"))
    hi_min = sh * 60 + sm + int(minutes)
    lows, highs, stamps = [], [], []
    for b in bars or []:
        ts = b[0]
        # (ts, low, high) vs (ts, open, high, low, close)
        lo, hi = (b[1], b[2]) if len(b) <= 3 else (b[3], b[2])
        day_minutes = ts.hour * 60 + ts.minute
        if not (sh * 60 + sm <= day_minutes < hi_min):
            continue
        if lo is None or hi is None:
            continue
        lows.append(float(lo))
        highs.append(float(hi))
        stamps.append(ts)
    if not lows:
        return {"low": None, "high": None, "mid": None, "bars": 0}
    return {"low": round(min(lows), 2), "high": round(max(highs), 2),
            "mid": round((min(lows) + max(highs)) / 2, 2),
            "bars": len(lows), "from": stamps[0], "to": stamps[-1]}


def resolve(cfg, or_range: dict) -> dict:
    """The levels the bot trades today, per cfg.level_mode.

    `source` says which path produced them, so the PLAN message can say
    "opening range" rather than implying the levels are gospel.
    """
    if cfg.level_mode == "manual":
        put, call = cfg.manual_level("put"), cfg.manual_level("call")
        return {"put": float(put), "call": float(call),
                "mid": round((float(put) + float(call)) / 2, 2),
                "source": "manual", "ready": True}
    lo, hi = or_range.get("low"), or_range.get("high")
    if lo is None or hi is None:
        return {"put": None, "call": None, "mid": None,
                "source": "opening_range", "ready": False,
                "why": "the opening range has no bars yet"}
    return {"put": float(lo), "call": float(hi), "mid": or_range["mid"],
            "source": "opening_range", "ready": True}


def expected_range(open_px, vix1d) -> dict | None:
    """open x (1 +/- VIX1D / 100 / sqrt(252)) — spec §4, INFORMATION ONLY.

    VIX1D is an annualised 1-day implied vol, so dividing by sqrt(252) is the
    one-day sigma. It is printed as a range and nothing else: no rule in this
    spec reads it, and it must not become one by accident.
    """
    if open_px is None or vix1d is None:
        return None
    sigma = float(vix1d) / 100.0 / math.sqrt(252.0)
    return {"low": round(float(open_px) * (1 - sigma), 2),
            "high": round(float(open_px) * (1 + sigma), 2),
            "sigma_pct": round(sigma * 100, 3),
            "source": f"VIX1D {float(vix1d):.1f} annualised"}


def bias(price, prev_close, mid) -> str:
    """Spec §5 bias. DISPLAY ONLY — it does not control entry.

    PUT below previous close AND below the opening-range midpoint; CALL above
    both; NEUTRAL otherwise. Kept separate from the entry rule on purpose: the
    two agreeing is informative, and folding them together would hide the
    disagreement that matters most.
    """
    if price is None or prev_close is None or mid is None:
        return "NEUTRAL"
    if price < prev_close and price < mid:
        return "PUT"
    if price > prev_close and price > mid:
        return "CALL"
    return "NEUTRAL"