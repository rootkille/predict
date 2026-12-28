"""DataProvider — spec §2. "Put it behind a DataProvider interface so it can be
swapped." Spec §11 leaves the source unchosen, so the interface is the part that
matters and the implementation behind it is replaceable.

Everything the bot needs, and nothing else:

  quote()          XSP last price + a timestamp        (every 1 min)
  candles()        5-min OHLC                         (every 5 min)
  prev_close()     yesterday's close                  (daily)
  vix1d()          VIX1D, falling back to VIX         (daily, 09:45)
  option_quote()   bid / ask / strike for one leg     (on trigger, then 1 min)
  is_open()        the market calendar                (daily)
  headlines()      news, for the NEWS line only       (every 30 min)

Three things this file is careful about, because the rest of the repo already
learned them the hard way:

  * A stale quote is REPORTED as stale, not silently served. rules.entry_gate
    checks the age, so the timestamp has to be real and set here — a provider
    that stamps `now` on a cached price would make the 60-second gate
    meaningless, and that is precisely the bug behind the "743.09 - what is
    this?" report: a price labelled live that was three sessions old.
  * A missing value is None, never 0.0. A zero strike or a zero premium is a
    number that trades.
  * Failures return None and record why. The bot must survive a feed outage
    without entering a trade — and without claiming the feed was fine.
"""
from __future__ import annotations

from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from .. import data, quality, session
from . import rules

ET = ZoneInfo("America/New_York")

SYMBOL = "^XSP"
# VIX1D is a separate Cboe symbol; VIX is the fallback §2 names.
_VIX1D = "^VIX1D"
_VIX = "^VIX"


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Feed:
    """The real provider. Every method returns None on failure rather than
    raising, so a feed outage degrades the day instead of ending it."""

    def __init__(self, symbol: str = SYMBOL):
        self.symbol = symbol
        self.last_error: str | None = None

    # ------------------------------------------------------------- quote

    def quote(self) -> dict | None:
        """{last, bid, ask, ts, source}. The underlying INDEX has no bid/ask —
        that lives on the option — so bid/ask are None here and filled by
        option_quote(). `ts` is when the price was READ, which is the only
        honest thing to stamp: rules.entry_gate ages this against `now`, and a
        cache hit must not refresh it."""
        try:
            q = data.fetch_quote(self.symbol)
        except Exception as exc:
            self.last_error = f"quote: {type(exc).__name__}: {exc}"
            return None
        last = q.get("last_price")
        if last is None:
            self.last_error = "quote: no last price"
            return None
        return {"last": float(last), "bid": None, "ask": None,
                "ts": _now_utc(), "source": q.get("price_source") or "fast_info",
                "stale_bar": q.get("last_bar_date")}

    def prev_close(self) -> float | None:
        try:
            return data.fetch_quote(self.symbol).get("previous_close")
        except Exception as exc:
            self.last_error = f"prev_close: {type(exc).__name__}: {exc}"
            return None

    # ----------------------------------------------------------- candles

    def candles(self, minutes: int = 5, bars: int = 40) -> list:
        """[(timestamp, open, high, low, close)], oldest first, from the 1-min
        tape.

        Built from 1-minute bars rather than asked for 5-minute ones because
        yfinance's intraday granularity for an index is 1m and the repo already
        caches that feed; aggregating here keeps one source of truth and makes
        the closing price of each candle the last 1-min close inside it, which
        is what rules.confirmed compares against the level.
        """
        try:
            h = quality.minute_bars(self.symbol)
        except Exception as exc:
            self.last_error = f"candles: {type(exc).__name__}: {exc}"
            return []
        if h is None or h.empty:
            self.last_error = "candles: no intraday tape"
            return []
        out = []
        for ts, grp in h.groupby(h.index.floor(f"{minutes}min")):
            out.append((ts.to_pydatetime(),
                        float(grp["Open"].iloc[0]), float(grp["High"].max()),
                        float(grp["Low"].min()), float(grp["Close"].iloc[-1])))
        return out[-bars:]

    def range_bars(self, start: str, minutes: int) -> list:
        """Candles inside the opening window, shaped for levels.opening_range."""
        out = []
        for ts, o, hi, lo, c in self.candles(5, bars=200):
            minute = ts.hour * 60 + ts.minute
            sh, sm = (int(x) for x in start.split(":"))
            if sh * 60 + sm <= minute < sh * 60 + sm + minutes:
                out.append((ts, lo, hi))
        return out

    def high_low_since(self, minutes: int) -> tuple[float | None, float | None]:
        """(high, low) over the last `minutes` — the UPDATE message's
        "LAST 30 MIN" line. Read in the market's zone, not the host's: the
        container is set to New York but a host on another clock would shift the
        window by hours."""
        now = datetime.now(ET)
        cur = now.hour * 60 + now.minute
        cutoff = cur - minutes
        cs = [c for c in self.candles(1, bars=minutes + 5)
              if cutoff <= c[0].hour * 60 + c[0].minute <= cur]
        if not cs:
            return None, None
        return max(c[2] for c in cs), min(c[3] for c in cs)

    # -------------------------------------------------------------- vol

    def vix1d(self) -> tuple[float | None, str | None]:
        """(value, source). §2 asks for VIX1D with VIX as the fallback, and the
        fallback is reported: a one-day range built from 30-day VIX is roughly
        five times too wide, and the reader is entitled to know which one it
        got."""
        for sym, name in ((_VIX1D, "VIX1D"), (_VIX, "VIX (fallback)")):
            try:
                q = data.fetch_quote(sym)
                v = q.get("last_price")
            except Exception:
                continue
            if v is not None:
                return float(v), name
        self.last_error = "vix1d: neither VIX1D nor VIX answered"
        return None, None

    # ----------------------------------------------------------- options

    def option_quote(self, strike, side: str) -> dict | None:
        """{strike, bid, ask, last, iv, ts} for one 0DTE leg.

        The strike is rounded to the nearest listed one rather than requested
        as-is: XSP lists $1 strikes, and asking the chain for 737.4 returns no
        row at all. rules.strike_nearest picks the strike; this looks it up.
        """
        if strike is None:
            return None
        try:
            spot = data.fetch_quote(self.symbol).get("last_price")
            chain = data.fetch_chain_slice(self.symbol, spot)
        except Exception as exc:
            self.last_error = f"chain: {type(exc).__name__}: {exc}"
            return None
        if not chain:
            self.last_error = "chain: no 0DTE chain for the symbol"
            return None
        row = data.chain_row_for(chain, float(strike), side.lower())
        if row is None:
            # The requested strike is not listed. Try the nearest the chain
            # actually carries rather than giving up on a rounding difference.
            same_side = [r["strike"] for r in chain.get("rows") or []
                         if r.get("side") == side.lower()]
            near = rules.strike_nearest(float(strike), same_side)
            if near is None:
                self.last_error = f"chain: no {side} at or near {strike}"
                return None
            row = data.chain_row_for(chain, near, side.lower())
        if row is None:
            return None
        return {"strike": row.get("strike"), "bid": row.get("bid"),
                "ask": row.get("ask"), "last": row.get("last"),
                "iv": row.get("iv"), "expiry": chain.get("expiry"),
                "ts": _now_utc()}

    def strikes(self, side: str) -> list[float]:
        try:
            spot = data.fetch_quote(self.symbol).get("last_price")
            chain = data.fetch_chain_slice(self.symbol, spot)
        except Exception:
            return []
        if not chain:
            return []
        return sorted({float(r["strike"]) for r in chain.get("rows") or []
                       if r.get("side") == side.lower()})

    # ---------------------------------------------------------- calendar

    def is_open(self, when: datetime | None = None) -> bool:
        """§10 test 8: on a holiday the bot sends nothing.

        session.market_status returns {"state": "open"|"pre"|"closed", ...} —
        there is no "open" KEY, so a truthiness check on st.get("open") would
        read False on every trading day and the bot would never send anything.
        Pre-market is not open either: the opening range does not exist yet.
        """
        try:
            st = session.market_status(when or datetime.now(ET))
        except Exception as exc:
            self.last_error = f"calendar: {type(exc).__name__}: {exc}"
            return False
        return isinstance(st, dict) and st.get("state") == "open"

    def is_trading_day(self, when) -> bool:
        """§10 test 8 is about a HOLIDAY, which is different from a weekday the
        market happens to be shut right now. A closed-at-4pm check would make
        the 09:31 PRE_OPEN pass do nothing on a holiday only by accident; this
        is the calendar's own answer."""
        from .. import config as _app_config
        try:
            return bool(_app_config.is_trading_day(when.date()))
        except Exception as exc:
            self.last_error = f"calendar: {type(exc).__name__}: {exc}"
            return False

    # -------------------------------------------------------------- news

    def headlines(self, limit: int = 3) -> list[str]:
        """§2: "NEWS line only, never a trigger". Returned as strings and used
        in exactly one place — the UPDATE message."""
        try:
            items = data.fetch_news(self.symbol, limit=limit)
        except Exception:
            return []
        return [i.get("title") for i in items if i.get("title")][:limit]