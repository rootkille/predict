"""Spec §2 — the DataProvider.

Nothing here touches the network. `Feed` reaches the repo's data layer through
three module globals (`data`, `quality`, `session`), so each test swaps in a
recording fake and asserts what the FEED does with the answer: what it passes
through, what it refuses to invent, and what it reports when the answer is
missing.

The refusals are the point. This is the module that stamps prices, and a
provider that stamps `now` on a three-session-old price is the bug behind the
"743.09 — what is this?" report. A provider that turns a missing premium into
0.0 is the same class of lie in a different costume.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from predict import data
from predict.signalbot import data_provider as dp

ET = ZoneInfo("America/New_York")


# ------------------------------------------------------------------ fakes


class FakeData:
    """Stands in for `predict.data`. Every hook records what it was asked for.

    `chain_row_for` is the real one, deliberately: it is a pure lookup over the
    chain dict and faking it would mean asserting against my own idea of the
    matching rule rather than the repo's.
    """

    chain_row_for = staticmethod(data.chain_row_for)

    def __init__(self, *, quote=None, chain=None, news=None, boom=None):
        self.quote_by_symbol = quote or {}
        self.chain = chain
        self.news = news or []
        self.boom = boom or set()        # symbols whose fetch raises
        self.asked: list[str] = []

    def _give(self, sym, key):
        self.asked.append(sym)
        if sym in self.boom:
            raise RuntimeError(f"{sym} is down")
        return self.quote_by_symbol.get(sym, {})

    def fetch_quote(self, symbol):
        return self._give(symbol, "quote")

    def fetch_chain_slice(self, symbol, spot, **kw):
        self.asked.append(f"chain:{symbol}")
        if symbol in self.boom:
            raise RuntimeError("chain is down")
        return self.chain

    def fetch_news(self, symbol, limit=20):
        # The limit is recorded, not applied. The real fetch_news does cap, but
        # if the fake capped too then Feed.headlines' own [:limit] would be
        # untestable — and it is the feed's cap that protects the UPDATE line.
        self.asked.append(f"news:{symbol}:{limit}")
        return list(self.news)


class FakeQuality:
    def __init__(self, bars="missing"):
        self.bars = bars
        self.asked: list[str] = []

    def minute_bars(self, symbol, **kw):
        self.asked.append(symbol)
        # isinstance, not ==: `bars` is a DataFrame for most of these tests, and
        # DataFrame == "raise" returns a DataFrame, which `if` cannot read
        if isinstance(self.bars, str):
            raise RuntimeError("tape is down")
        return self.bars


def feed_with(monkeypatch, *, quote=None, chain=None, news=None, bars="missing",
              boom=None) -> dp.Feed:
    f = dp.Feed()
    monkeypatch.setattr(dp, "data", FakeData(quote=quote, chain=chain,
                                             news=news, boom=boom))
    monkeypatch.setattr(dp, "quality", FakeQuality(bars))
    return f


def tape(rows) -> pd.DataFrame:
    """rows: [(hhmm, open, high, low, close)] on a trading morning."""
    idx = [datetime.combine(datetime(2026, 12, 28).date(),
                            datetime.min.time()).replace(
                                hour=int(t[:2]), minute=int(t[2:]),
                                tzinfo=ET) for t, *_ in rows]
    return pd.DataFrame(
        {"Open": [r[1] for r in rows], "High": [r[2] for r in rows],
         "Low": [r[3] for r in rows], "Close": [r[4] for r in rows]},
        index=pd.DatetimeIndex(idx))


PX = {"last_price": 737.20, "previous_close": 734.10,
      "price_source": "fast_info", "last_bar_date": "2026-12-28"}


# ------------------------------------------------------------------ quote


def test_the_quote_carries_the_price_and_no_pretend_bid(monkeypatch):
    f = feed_with(monkeypatch, quote={"^XSP": dict(PX)})
    q = f.quote()
    assert q["last"] == 737.20
    # The index has no bid or ask. Inventing one here would hand entry_gate a
    # two-sided quote to price an option against.
    assert q["bid"] is None and q["ask"] is None
    assert f.last_error is None


def test_the_quote_is_stamped_when_it_was_read(monkeypatch):
    f = feed_with(monkeypatch, quote={"^XSP": dict(PX)})
    before = datetime.now(ZoneInfo("UTC"))
    q = f.quote()
    ts = datetime.fromisoformat(q["ts"])
    # rules.quote_age_sec ages this against `now`, so the stamp has to be real
    # and offset-aware — a naive one is refused rather than guessed at. It is
    # second-granular, so it may land up to a second before `before`.
    assert ts.tzinfo is not None
    assert before - timedelta(seconds=1) <= ts <= datetime.now(ZoneInfo("UTC"))


def test_a_quote_with_no_last_price_is_a_failure_not_a_zero(monkeypatch):
    f = feed_with(monkeypatch, quote={"^XSP": {"last_price": None}})
    assert f.quote() is None
    assert "no last price" in f.last_error


def test_a_feed_that_raises_is_reported_and_returns_nothing(monkeypatch):
    f = feed_with(monkeypatch, boom={"^XSP"})
    assert f.quote() is None
    assert "quote:" in f.last_error and "down" in f.last_error


def test_the_previous_close_is_passed_through(monkeypatch):
    f = feed_with(monkeypatch, quote={"^XSP": dict(PX)})
    assert f.prev_close() == 734.10


# ---------------------------------------------------------------- candles


def test_one_minute_tape_is_aggregated_into_five_minute_candles(monkeypatch):
    # The low is in the MIDDLE of the bucket, and so is the high, so a candle
    # built from its first minute reads a low 1.3 points too high — enough to
    # put the PUT level on the wrong side of the tape.
    bars = tape([("0930", 737.0, 737.4, 737.2, 737.2),
                 ("0931", 737.2, 737.5, 737.0, 737.1),
                 ("0932", 737.1, 737.9, 737.1, 737.8),
                 ("0933", 737.8, 738.0, 735.9, 737.7),
                 ("0934", 737.7, 737.7, 737.2, 737.3),
                 ("0935", 737.3, 737.6, 737.1, 737.5)])
    f = feed_with(monkeypatch, bars=bars)
    out = f.candles(5)
    # six 1-min rows straddle the boundary: 09:30-09:34 is one candle, 09:35 starts
    # the next. A tape that stopped at :34 would not show the split.
    assert [(c[0].minute, c[4]) for c in out] == [(30, 737.3), (35, 737.5)]
    ts, o, hi, lo, c = out[0]
    assert (ts.hour, ts.minute) == (9, 30)
    assert o == 737.0            # first open of the bucket
    assert hi == 738.0           # the whole bucket's high
    assert lo == 735.9           # the whole bucket's low
    assert c == 737.3            # the LAST close in it, not the first


def test_the_closing_price_is_the_last_one_not_the_first(monkeypatch):
    """The confirmation compares closes against the level. A bucket whose close
    was its first minute's open would confirm on prices that were already gone."""
    bars = tape([("0930", 740.0, 740.0, 736.0, 736.5)])
    f = feed_with(monkeypatch, bars=bars)
    assert f.candles(5)[0][4] == 736.5


def test_candles_come_back_oldest_first(monkeypatch):
    bars = tape([("0930", 737.0, 737.0, 737.0, 737.0),
                 ("0940", 738.0, 738.0, 738.0, 738.0)])
    f = feed_with(monkeypatch, bars=bars)
    out = f.candles(5)
    assert [c[0].minute for c in out] == [30, 40]


def test_the_bar_ceiling_keeps_the_newest_candles(monkeypatch):
    """`bars` is a ceiling on how far BACK the feed reaches, not how many rows
    it returns from the front. Taking the first five would hand the bot a tape
    from an hour ago and confirm the level against prices nobody can act on."""
    rows = [(f"{9 + (30 + i) // 60:02d}{(30 + i) % 60:02d}", 737.0, 737.0,
             737.0, 737.0 + i) for i in range(60)]
    f = feed_with(monkeypatch, bars=tape(rows))
    out = f.candles(5, bars=5)
    assert len(out) == 5
    assert out[-1][4] == 737.0 + 59        # the most recent minute
    assert out[0][0].minute == 5           # 10:05, the fifth candle back


def test_no_tape_is_an_empty_list_and_a_recorded_reason(monkeypatch):
    f = feed_with(monkeypatch, bars=None)
    assert f.candles() == []
    assert "no intraday tape" in f.last_error


def test_a_tape_that_raises_is_also_an_empty_list(monkeypatch):
    f = feed_with(monkeypatch, bars="raise")
    assert f.candles() == []
    assert "candles:" in f.last_error


# ---------------------------------------------------------- opening range


def test_the_opening_window_covers_the_first_thirty_minutes(monkeypatch):
    rows = [("0930", 737.0, 738.0, 736.0, 737.0),
            ("0950", 737.0, 739.0, 735.0, 737.0),
            ("0959", 737.0, 739.5, 734.5, 737.0),
            ("1000", 737.0, 741.0, 734.0, 737.0)]
    f = feed_with(monkeypatch, bars=tape(rows))
    out = f.range_bars("09:30", 30)
    # 10:00 is the first candle OUTSIDE the window, not the last one in it. The
    # 09:59 minute is carried by the 09:55 candle, which is what its timestamp
    # says: the opening range is the union of five-minute candles, not minutes.
    assert [b[0].minute for b in out] == [30, 50, 55]


def test_the_opening_bars_are_low_high_triples(monkeypatch):
    """levels.opening_range reads (ts, low, high). Handing it OHLC rows would
    put the PUT level points too high on a gap-up candle."""
    f = feed_with(monkeypatch, bars=tape([("0930", 737.0, 740.0, 730.0, 737.0)]))
    ts, lo, hi = f.range_bars("09:30", 30)[0]
    assert (lo, hi) == (730.0, 740.0)


# ------------------------------------------------------------- day range


def test_the_recent_range_is_high_and_low_over_the_window(monkeypatch):
    now = datetime.now(ET)
    start = now - timedelta(minutes=2)
    rows = []
    for i in range(3):
        t = start + timedelta(minutes=i)
        rows.append((t.strftime("%H%M"), 737.0, 738.0 + i, 736.0 - i, 737.0))
    f = feed_with(monkeypatch, bars=tape(rows))
    hi, lo = f.high_low_since(30)
    assert (hi, lo) == (740.0, 734.0)


def test_no_recent_bars_is_two_nones_not_two_zeros(monkeypatch):
    f = feed_with(monkeypatch, bars=None)
    assert f.high_low_since(30) == (None, None)


def test_the_window_is_measured_in_time_not_in_bars(monkeypatch):
    """`candles(1, bars=minutes + 5)` caps by BAR COUNT, so on a tape with a
    gap those are not the same 30 minutes. Without the clock filter a bar from
    before the gap would be reported as part of "LAST 30 MIN" — and on a thin
    index tape a gap is exactly what you get."""
    now = datetime.now(ET)
    rows = [((now - timedelta(minutes=2)).strftime("%H%M"), 737.0, 738.0,
             736.0, 737.0),
            ((now - timedelta(minutes=1)).strftime("%H%M"), 737.0, 738.5,
             735.5, 737.0),
            (now.strftime("%H%M"), 737.0, 739.0, 734.0, 737.0)]
    # a bar from an hour ago, wildly outside the window, still inside the bar cap
    gap = now - timedelta(minutes=60)
    rows.append((gap.strftime("%H%M"), 737.0, 999.0, 100.0, 737.0))
    f = feed_with(monkeypatch, bars=tape(rows))
    hi, lo = f.high_low_since(30)
    assert (hi, lo) == (739.0, 734.0)


# ------------------------------------------------------------------ vol


def test_vix1d_is_preferred_and_says_so(monkeypatch):
    f = feed_with(monkeypatch, quote={"^VIX1D": {"last_price": 13.4},
                                      "^VIX": {"last_price": 17.0}})
    v, src = f.vix1d()
    assert (v, src) == (13.4, "VIX1D")


def test_the_fallback_to_thirty_day_vix_is_reported(monkeypatch):
    """A one-day range built from 30-day VIX is roughly five times too wide.
    The reader has to be told which one the number came from."""
    f = feed_with(monkeypatch, quote={"^VIX": {"last_price": 17.0}})
    v, src = f.vix1d()
    assert (v, src) == (17.0, "VIX (fallback)")


def test_when_both_vol_symbols_are_dead_the_range_is_unavailable(monkeypatch):
    f = feed_with(monkeypatch, quote={})
    assert f.vix1d() == (None, None)
    assert f.last_error is not None


def test_a_vol_symbol_that_raises_falls_through_to_the_next(monkeypatch):
    f = feed_with(monkeypatch, quote={"^VIX": {"last_price": 17.0}},
                  boom={"^VIX1D"})
    assert f.vix1d() == (17.0, "VIX (fallback)")


# ---------------------------------------------------------------- options


CHAIN = {"expiry": "2026-12-28", "rows": [
    {"strike": 736.0, "side": "put", "bid": 1.20, "ask": 1.25, "last": 1.22,
     "iv": 0.14},
    {"strike": 737.0, "side": "put", "bid": 1.40, "ask": 1.45, "last": 1.42,
     "iv": 0.15},
    {"strike": 737.0, "side": "call", "bid": 1.45, "ask": 1.50, "last": 1.47,
     "iv": 0.15},
]}


def test_an_option_quote_is_the_listed_leg_and_nothing_else(monkeypatch):
    f = feed_with(monkeypatch, quote={"^XSP": dict(PX)}, chain=CHAIN)
    q = f.option_quote(737.0, "PUT")
    assert q["strike"] == 737.0 and q["bid"] == 1.40 and q["ask"] == 1.45
    assert q["expiry"] == "2026-12-28"
    assert q["ts"]


def test_the_side_picks_the_leg_not_the_higher_price(monkeypatch):
    f = feed_with(monkeypatch, quote={"^XSP": dict(PX)}, chain=CHAIN)
    assert f.option_quote(737.0, "CALL")["bid"] == 1.45


def test_an_unlisted_strike_falls_back_to_the_nearest_one(monkeypatch):
    """XSP lists whole dollars. Asking the chain for 737.6 returns nothing, and
    refusing the trade over a rounding difference would be the wrong refusal."""
    f = feed_with(monkeypatch, quote={"^XSP": dict(PX)}, chain=CHAIN)
    q = f.option_quote(736.6, "PUT")
    assert q["strike"] == 737.0


def test_no_expiry_is_not_a_trade(monkeypatch):
    f = feed_with(monkeypatch, quote={"^XSP": dict(PX)}, chain=None)
    assert f.option_quote(737.0, "PUT") is None
    assert "no 0DTE chain" in f.last_error


def test_a_side_the_chain_does_not_list_at_all_is_reported(monkeypatch):
    """strike_nearest picks the closest listed strike with no distance cap, so
    "no answer" can only mean the side is missing entirely."""
    call_only = {"expiry": "2026-12-28", "rows": CHAIN["rows"][-1:]}
    f = feed_with(monkeypatch, quote={"^XSP": dict(PX)}, chain=call_only)
    assert f.option_quote(737.0, "PUT") is None
    assert "no PUT" in f.last_error


def test_no_strike_needs_no_chain_lookup(monkeypatch):
    d = FakeData(quote={"^XSP": dict(PX)}, chain=CHAIN)
    f = dp.Feed()
    monkeypatch.setattr(dp, "data", d)
    assert f.option_quote(None, "PUT") is None
    assert d.asked == []


def test_the_listed_strikes_are_sorted_deduped_and_one_sided(monkeypatch):
    chain = {"rows": [{"strike": 738.0, "side": "put"},
                      {"strike": 736.0, "side": "put"},
                      {"strike": 736.0, "side": "put"},
                      {"strike": 735.0, "side": "call"}]}
    f = feed_with(monkeypatch, quote={"^XSP": dict(PX)}, chain=chain)
    assert f.strikes("PUT") == [736.0, 738.0]


# -------------------------------------------------------------- calendar


def test_the_market_is_open_mid_session(monkeypatch):
    """session.market_status answers {"state": "open"}. There is no "open" KEY,
    so a truthiness check on st.get("open") reads False every single trading day
    and the bot never sends anything at all."""
    f = dp.Feed()
    when = datetime(2026, 12, 29, 10, 15, tzinfo=ET)      # a Tuesday
    assert dp.ET is not None and when.weekday() == 1
    assert f.is_open(when) is True


def test_premarket_is_not_open(monkeypatch):
    """The opening range does not exist before 09:30, so a PRE_OPEN pass must
    not be told the market is open."""
    f = dp.Feed()
    assert f.is_open(datetime(2026, 12, 29, 9, 15, tzinfo=ET)) is False


def test_after_the_bell_is_not_open_either(monkeypatch):
    """Only the one state counts as open. Anything written as "not pre" would
    call the after-hours tape open and trade a stale close."""
    f = dp.Feed()
    assert f.is_open(datetime(2026, 12, 29, 16, 30, tzinfo=ET)) is False


def test_a_holiday_is_closed(monkeypatch):
    f = dp.Feed()
    assert f.is_open(datetime(2026, 12, 25, 10, 0, tzinfo=ET)) is False


def test_a_holiday_is_not_a_trading_day(monkeypatch):
    f = dp.Feed()
    assert f.is_trading_day(datetime(2026, 12, 25, 10, 0, tzinfo=ET)) is False
    assert f.is_trading_day(datetime(2026, 12, 29, 10, 0, tzinfo=ET)) is True


def test_a_weekend_is_neither(monkeypatch):
    f = dp.Feed()
    sat = datetime(2026, 12, 26, 10, 0, tzinfo=ET)
    assert f.is_open(sat) is False and f.is_trading_day(sat) is False


def test_a_calendar_that_cannot_answer_says_the_market_is_shut(monkeypatch):
    class Boom:
        def market_status(self, when=None):
            raise RuntimeError("no calendar")

    f = dp.Feed()
    monkeypatch.setattr(dp, "session", Boom())
    assert f.is_open(datetime(2026, 12, 29, 10, 0, tzinfo=ET)) is False
    assert "calendar:" in f.last_error


# ----------------------------------------------------------------- news


def test_headlines_are_titles_and_only_they_are(monkeypatch):
    f = feed_with(monkeypatch, news=[{"title": "CPI comes in cool"},
                                     {"body": "no title"},
                                     {"title": "Oil slides"},
                                     {"title": "Fourth"}])
    # limit=4 so the data layer passes all four through and the title filter is
    # the only thing under test
    assert f.headlines(limit=4) == ["CPI comes in cool", "Oil slides", "Fourth"]


def test_the_headline_count_is_asked_for_and_honoured(monkeypatch):
    d = FakeData(news=[{"title": f"story {i}"} for i in range(6)])
    f = dp.Feed()
    monkeypatch.setattr(dp, "data", d)
    assert f.headlines(limit=2) == ["story 0", "story 1"]
    assert "news:^XSP:2" in d.asked


def test_a_news_outage_is_an_empty_line_not_a_crash(monkeypatch):
    class Boom:
        def fetch_news(self, symbol, limit=20):
            raise RuntimeError("rss is down")

    f = feed_with(monkeypatch)
    monkeypatch.setattr(dp, "data", Boom())
    assert f.headlines() == []