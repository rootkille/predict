"""How far the S&P 500 is likely to go, and by when.

Direction could not be predicted in any test this app ran; distance can. The
constants come from scripts/backtest_ranges.py, which fits them on older days
and checks them on newer ones. Nothing here says which way the price will go.
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import config, events

# Only measured on ^XSP. The others follow the same index.
SYMBOLS = {"^XSP", "^GSPC", "^SPX", "SPY"}

# Measured widths, in units of the day's sigma from the PRIOR session's ^VIX1D
# close. Written by scripts/backtest_ranges.py --save. A single formula was
# tried first and was too tight in the morning and too wide in the afternoon.
TABLE_FILE = Path(__file__).with_name("ranges_table.json")
NODES = [0, 60, 120, 180, 240, 300, 360, 390]     # minutes after the open
CHECKPOINTS = [60, 150, 270]          # 10:30, 12:00, 14:00, then the close
MIN_WINDOW = 15                       # a mark nearer than this says nothing


def clock(minute: float) -> str:
    m = int(config.MARKET_OPEN_MIN + minute)
    return f"{m // 60:02d}:{m % 60:02d}"


@lru_cache(maxsize=1)
def table() -> dict:
    return json.loads(TABLE_FILE.read_text())


def _cell(minute: float) -> tuple[int, float]:
    m = min(max(minute, 0.0), NODES[-1])
    i = next(k for k in range(len(NODES) - 1) if m <= NODES[k + 1])
    return i, (m - NODES[i]) / (NODES[i + 1] - NODES[i])


def _mix(a: float, b: float, f: float) -> float:
    """Between two measured widths. Squared, because variance adds with time."""
    return math.sqrt((1 - f) * a * a + f * b * b)


def width(tab: dict, key: str, start: float, end: float) -> float:
    """The measured width from `start` to `end`; tab[key][i][j] is node to node."""
    i, fs = _cell(start)
    j, fe = _cell(end)
    w = tab[key]
    return _mix(_mix(w[i][j], w[i][j + 1], fe),
                _mix(w[i + 1][j], w[i + 1][j + 1], fe), fs)


def chance(tab: dict, key: str, start: float, x: float) -> float:
    """Chance of a move of x or more, one side, between `start` and the close."""
    i, f = _cell(start)
    probs = tab[key + "_p"]
    xs = [_mix(a, b, f) for a, b in zip(tab[key][i], tab[key][i + 1])]
    if x <= 0:
        return probs[0]
    for k in range(len(xs) - 1):
        if x <= xs[k + 1]:
            span = xs[k + 1] - xs[k]
            t = (x - xs[k]) / span if span > 0 else 1.0
            return probs[k] + (probs[k + 1] - probs[k]) * t
    return probs[-1]                   # the rarest level measured


def pace_factor(tab: dict, start: float, last_hour: float | None) -> float:
    """Wider after a busy hour, narrower after a quiet one. `last_hour` is its
    high-to-low in units of the day's sigma; None means unknown, so no change."""
    if not last_hour or last_hour <= 0 or start < NODES[1]:
        return 1.0
    i, f = _cell(start)
    b, typ = tab["pace"]["beta"], tab["pace"]["typical"]
    beta = b[i] + (b[i + 1] - b[i]) * f
    usual = typ[i] + (typ[i + 1] - typ[i]) * f
    # one wild or dead hour is capped at what the history held
    return min(max(last_hour / usual, 1 / 3), 3.0) ** beta


def last_hour_range(symbol: str, now: datetime) -> float | None:
    """High to low over the last 60 minutes, in index points."""
    from . import quality
    try:
        bars = quality.effective_bars(symbol)[0]
        w = bars[(bars.index > now - timedelta(minutes=60)) & (bars.index <= now)]
        # half the hour missing would read as a quiet market
        if len(w) < 30:
            return None
        return float(w["High"].max() - w["Low"].min())
    except Exception:
        return None


def day_sigma_pct(session_date) -> float | None:
    """One day's sigma from the last ^VIX1D close BEFORE this session, which is
    what the constants were fitted on. An old close is refused, not used."""
    from . import signals
    try:
        c = signals._bars("^VIX1D", "1mo", "1d")["Close"].dropna()
        days = [(t.date(), float(v)) for t, v in c.items() if t.date() < session_date]
    except Exception:
        return None
    if not days or (session_date - days[-1][0]).days > 5 or days[-1][1] <= 0:
        return None
    return days[-1][1] / math.sqrt(config.TRADING_DAYS_PER_YEAR)


FED_AT = 270                          # 14:00, when a Fed decision comes out


def fed_factor(tab: dict, start: float) -> float:
    """How much farther the price goes on a Fed day, from `start` to the close.
    Without this the 85% range held on 9 of 30 Fed days after 14:00."""
    f = tab["fed"]
    return float(np.interp(start, f["from"], f["times"]))


class Outlook:
    """Ranges and chances from `start` (minutes after the open) at `price`."""

    def __init__(self, price: float, sigma_pct: float, start: float, close: float,
                 last_hour: float | None = None, fed: bool = False):
        self.price, self.start, self.close = price, max(start, 0.0), close
        self.unit = price * sigma_pct / 100.0
        # to the close on a Fed day: a quiet hour before 14:00 means nothing
        self.fed_unit = self.unit * fed_factor(table(), self.start) if fed else None
        self.unit *= pace_factor(table(), self.start,
                                 last_hour / self.unit if last_hour else None)

    def _w(self, key: str, end: float) -> float:
        u = self.fed_unit if self.fed_unit and end > FED_AT else self.unit
        return u * width(table(), key, self.start, end)

    def ladder(self) -> list[dict]:
        marks = [m for m in CHECKPOINTS if m < self.close] + [self.close]
        out = []
        for m in marks:
            if m - self.start < MIN_WINDOW:
                continue
            w, x = self._w("r85", m), self._w("r97", m)
            out.append({"by": clock(m), "points": round(w, 2),
                        "low": round(self.price - w, 2),
                        "high": round(self.price + w, 2),
                        "extreme_low": round(self.price - x, 2),
                        "extreme_high": round(self.price + x, 2)})
        return out

    def _measurable(self) -> bool:
        # the chances were measured to a 16:00 close, not a 13:00 one
        return self.unit > 0 and self.close == NODES[-1] \
            and self.close - self.start >= MIN_WINDOW

    def chance_touch(self, level: float) -> float | None:
        """Chance the price reaches `level` at any point before the close."""
        if not self._measurable():
            return None
        return round(chance(table(), "touch", self.start,
                            abs(level - self.price) / (self.fed_unit or self.unit)), 2)

    def chance_finish(self, level: float, above: bool) -> float | None:
        """Chance the close is past `level` on the side asked for."""
        if not self._measurable():
            return None
        d = (level - self.price) / (self.fed_unit or self.unit) * (1 if above else -1)
        p = chance(table(), "finish", self.start, abs(d))
        return round(p if d >= 0 else 1 - p, 2)


def outlook(symbol: str, price: float | None, session_date,
            now: datetime) -> Outlook | None:
    """None when the symbol was never measured or the inputs are missing.
    Before the open, `price` stands in for the opening price."""
    if symbol not in SYMBOLS or not price:
        return None
    s = day_sigma_pct(session_date)
    if not s:
        return None
    close = config.session_close_min(session_date) - config.MARKET_OPEN_MIN
    start = 0.0
    if session_date == now.date():
        start = now.hour * 60 + now.minute + now.second / 60 - config.MARKET_OPEN_MIN
    if start >= close:
        return None
    hour = last_hour_range(symbol, now) if start >= NODES[1] else None
    return Outlook(float(price), s, start, close, hour, bool(events.fed_day(session_date)))
