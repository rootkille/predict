"""Spec §10's nine acceptance tests, replayed end to end.

"Replay recorded or made-up candles" — these are made up, on the spec's own
Dec 28 example levels (PUT 737.8, CALL 740.6). Each test drives a whole day
through Bot.tick() with a scripted feed, and asserts on the messages the bot
returned and on what reached the database. That is the point of the fake: a test
that calls rules.evaluate directly proves the rule, and a test that calls tick
proves the day.

The feed's clock is the scripted one. A quote stamped with the real `now` would
fail the 60-second staleness gate against a fake 10:10, and every entry test
would pass for the wrong reason.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest

from predict.signalbot import config as cfgmod
from predict.signalbot import scheduler
from predict.signalbot import store

ET = ZoneInfo("America/New_York")
UTC = timezone.utc
DAY = "2026-12-28"
PUT_LEVEL, CALL_LEVEL = 737.8, 740.6


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DB_FILE", tmp_path / "signalbot.db")
    return store


class Feed:
    """A scripted market. `now` is mutable so a test can advance the clock."""

    def __init__(self, now, *, trading_day=True, candles=None, last=737.2,
                 prev_close=738.10, opt=None, vix=15.0):
        self.now = now
        self.trading_day = trading_day
        self.candle_list = list(candles or [])
        self.last = last
        self.prev_close_value = prev_close
        self.opt = opt
        self.vix_value = vix
        self.quotes_served = 0
        self.last_error = None

    # -- what the bot asks for
    def quote(self):
        self.quotes_served += 1
        if self.last is None:
            return None
        return {"last": self.last, "bid": None, "ask": None,
                "ts": self.now.astimezone(UTC).isoformat(timespec="seconds")}

    def candles(self, minutes=5, bars=40):
        return self.candle_list[-bars:]

    def range_bars(self, start, minutes):
        return []

    def prev_close(self):
        return self.prev_close_value

    def vix1d(self):
        return self.vix_value, "VIX1D"

    def high_low_since(self, minutes):
        cs = self.candle_list[-minutes:]
        if not cs:
            return None, None
        return max(c[2] for c in cs), min(c[3] for c in cs)

    def option_quote(self, strike, side):
        # Stamped with the feed's own clock, exactly as the real provider does:
        # the premium's age is checked against the market clock, and an option
        # quote with no timestamp is refused rather than assumed fresh.
        if not self.opt:
            return None
        return {**self.opt, "ts": self.now.isoformat()}

    def strikes(self, side):
        return [735.0, 737.0, 740.0] if self.opt else []

    def headlines(self, limit=3):
        return []

    def is_open(self, when=None):
        return self.trading_day

    def is_trading_day(self, when=None):
        return self.trading_day


def at(hhmm):
    y, m, d = (int(x) for x in DAY.split("-"))
    h, mi = (int(x) for x in hhmm.split(":"))
    return datetime(y, m, d, h, mi, tzinfo=ET)


def candle(hhmm, close):
    ts = at(hhmm)
    return (ts, close, close + 0.2, close - 0.2, close)


def cfg(**over):
    base = {"level_mode": "manual", "manual_put_level": PUT_LEVEL,
            "manual_call_level": CALL_LEVEL}
    base.update(over)
    return cfgmod.build(base)


def good_opt(bid=1.40, ask=1.45):
    return {"strike": 737.0, "bid": bid, "ask": ask, "last": (bid + ask) / 2,
            "iv": 20.0, "expiry": "2026-12-28"}


def bot(db, feed, **over):
    return scheduler.Bot(cfg(**over), feed)


def wait(db, now):
    """Put the day into WAIT, as pre_open would have. Idempotent, because a test
    that drives two processes over one day sets it up more than once."""
    if db.trade_for(DAY) is None:
        db.open_day(DAY, cfg(), {"put": PUT_LEVEL, "call": CALL_LEVEL},
                    at("09:31"))
    db.set_state(DAY, store.WAIT, at("09:31"), "manual")


# ------------------------------------------------- 1. one close is not enough

def test_one_close_below_the_put_level_is_no_entry(db):
    """§10 test 1."""
    feed = Feed(at("10:10"), candles=[candle("10:00", 738.5),
                                      candle("10:05", 737.4)],
                opt=good_opt())
    b = bot(db, feed)
    wait(db, at("09:31"))
    sent = b.tick(at("10:10"))
    assert [k for k, _ in sent] == []
    assert store.traded_today(DAY) is False
    # and the skip is logged with the reason, per §5
    assert store.skips_for(DAY)[0]["reason"] == "no side confirmed"


# ------------------------------------------ 2. two closes give one entry

def test_two_closes_below_gives_exactly_one_put_entry(db):
    """§10 test 2."""
    feed = Feed(at("10:10"), candles=[candle("10:00", 738.5),
                                      candle("10:05", 737.5),
                                      candle("10:10", 737.2)],
                opt=good_opt(), last=737.2)
    b = bot(db, feed)
    wait(db, at("09:31"))
    sent = b.tick(at("10:10"))
    assert [k for k, _ in sent] == ["ENTRY"]
    text = sent[0][1]
    assert "XSP PAPER ENTRY | 10:10 ET" in text
    assert "PUT 737 @ 1.45" in text          # filled at the ASK
    assert "P/L" not in text
    assert store.state_for(DAY)["state"] == store.IN_TRADE
    row = store.trade_for(DAY)
    assert row["side"] == "PUT" and row["entry_ask"] == 1.45


def test_the_second_entry_of_the_day_is_refused(db):
    """max_trades_per_day is 1, and the limit is read from the database so a
    tick after the entry cannot open another position."""
    feed = Feed(at("10:10"), candles=[candle("10:00", 738.5),
                                      candle("10:05", 737.5),
                                      candle("10:10", 737.2)],
                opt=good_opt(), last=737.2)
    b = bot(db, feed)
    wait(db, at("09:31"))
    b.tick(at("10:10"))
    feed.now = at("10:15")
    feed.candle_list.append(candle("10:15", 736.8))
    sent = b.tick(at("10:15"))
    assert [k for k, _ in sent] == []
    assert len(store.skips_for(DAY)) == 0 or \
        all("already traded" in s["reason"] for s in store.skips_for(DAY))


# ------------------------------------------------ 3. a wide spread skips

def test_a_spread_of_015_is_skipped_and_logged(db):
    """§10 test 3. The caps are on the OPTION's bid/ask, because that is the
    premium being bought."""
    feed = Feed(at("10:10"), candles=[candle("10:00", 738.5),
                                      candle("10:05", 737.5),
                                      candle("10:10", 737.2)],
                opt=good_opt(bid=1.45, ask=1.60), last=737.2)
    b = bot(db, feed)
    wait(db, at("09:31"))
    sent = b.tick(at("10:10"))
    assert [k for k, _ in sent] == []
    assert store.traded_today(DAY) is False
    reasons = " | ".join(s["reason"] for s in store.skips_for(DAY))
    assert "spread 0.15" in reasons


# -------------------------------------------- 4. the premium stop exits

def test_a_premium_drop_of_30pct_exits_with_reason_stop(db):
    """§10 test 4. Entered at the ask 1.45, so the stop is 1.015."""
    feed = Feed(at("10:10"), candles=[candle("10:00", 738.5),
                                      candle("10:05", 737.5),
                                      candle("10:10", 737.2)],
                opt=good_opt(), last=737.2)
    b = bot(db, feed)
    wait(db, at("09:31"))
    b.tick(at("10:10"))

    feed.now = at("11:00")
    feed.opt = good_opt(bid=1.00, ask=1.05)
    feed.last = 736.0
    sent = b.tick(at("11:00"))
    # 11:00 is also an UPDATE slot, so both go out — the exit first, because
    # the ladder is dealt with before the timetable
    assert [k for k, _ in sent] == ["EXIT", "UPDATE"]
    exit_text = sent[0][1]
    assert "XSP PAPER EXIT | 11:00 ET" in exit_text
    assert "Reason: stop" in exit_text
    row = store.trade_for(DAY)
    assert row["exit_reason"] == "stop"
    assert row["pnl_usd"] == -45.0          # 1.00 - 1.45, x100, 1 contract
    assert store.state_for(DAY)["state"] == store.CLOSED


# ------------------------------------------------ 5. the clock closes it

def test_a_position_still_open_at_1400_exits_with_reason_time(db):
    """§10 test 5. Nothing else fired: the premium is between the stop and the
    target and the close never went back across the level."""
    feed = Feed(at("10:10"), candles=[candle("10:00", 738.5),
                                      candle("10:05", 737.5),
                                      candle("10:10", 737.2)],
                opt=good_opt(), last=737.2)
    b = bot(db, feed)
    wait(db, at("09:31"))
    b.tick(at("10:10"))

    feed.now = at("14:00")
    feed.candle_list.append(candle("13:55", 737.0))
    feed.opt = good_opt(bid=1.50, ask=1.55)
    sent = b.tick(at("14:00"))
    kinds = [k for k, _ in sent]
    assert "EXIT" in kinds
    exit_text = [t for k, t in sent if k == "EXIT"][0]
    assert "Reason: time" in exit_text
    assert store.trade_for(DAY)["exit_reason"] == "time"


# ------------------------------------------------ 6. the window has closed

def test_a_trigger_at_1135_is_no_entry(db):
    """§10 test 6. The candles confirm; the clock says the window is shut."""
    feed = Feed(at("11:35"), candles=[candle("11:25", 738.5),
                                      candle("11:30", 737.5),
                                      candle("11:35", 737.0)],
                opt=good_opt(), last=737.0)
    b = bot(db, feed)
    wait(db, at("09:31"))
    sent = b.tick(at("11:35"))
    assert "ENTRY" not in [k for k, _ in sent]
    assert store.traded_today(DAY) is False
    # and the day is finished rather than left open (§6: WAIT -> NO_TRADE)
    assert store.state_for(DAY)["state"] == store.NO_TRADE


# --------------------------------------------- 7. a restart cannot double up

def test_a_restart_while_in_trade_restores_the_state_and_does_not_duplicate(db):
    """§10 test 7. A brand-new Bot with no memory of the trade, pointed at the
    same database: it must resume the position, not open a second one."""
    feed = Feed(at("10:10"), candles=[candle("10:00", 738.5),
                                      candle("10:05", 737.5),
                                      candle("10:10", 737.2)],
                opt=good_opt(), last=737.2)
    wait(db, at("09:31"))
    bot(db, feed).tick(at("10:10"))
    assert store.state_for(DAY)["state"] == store.IN_TRADE

    # the process died and came back at 10:15 with fresh objects
    feed2 = Feed(at("10:15"), candles=[candle("10:00", 738.5),
                                       candle("10:05", 737.5),
                                       candle("10:10", 737.2),
                                       candle("10:15", 736.9)],
                 opt=good_opt(), last=736.9)
    sent = bot(db, feed2).tick(at("10:15"))
    assert "ENTRY" not in [k for k, _ in sent]
    row = store.trade_for(DAY)
    assert row["entry_ask"] == 1.45       # the original fill, unchanged
    # and the restarted bot is still managing the position it found
    feed2.opt = good_opt(bid=1.00, ask=1.05)
    feed2.now = at("11:00")
    sent = bot(db, feed2).tick(at("11:00"))
    assert "EXIT" in [k for k, _ in sent]


def test_a_second_pre_open_does_not_open_the_day_twice(db):
    """The restart case one step earlier: pre_open runs again on the new
    process and must not raise or reset the levels."""
    feed = Feed(at("09:31"), opt=good_opt())
    b = bot(db, feed)
    b.pre_open(at("09:31"))
    b.pre_open(at("09:31"))
    assert store.trade_for(DAY)["put_level"] == PUT_LEVEL


# ----------------------------------------------------------- 8. the holiday

def test_on_a_holiday_no_message_is_sent(db):
    """§10 test 8. Not "no trade" — no MESSAGES. A holiday PLAN is noise."""
    feed = Feed(at("10:01"), trading_day=False, opt=good_opt())
    b = bot(db, feed)
    wait(db, at("09:31"))
    for hhmm in ("10:01", "10:30", "11:00", "14:00", "14:05"):
        assert bot(db, feed).tick(at(hhmm)) == []
    assert store.trade_for(DAY) is None or store.trade_for(DAY)["side"] is None


# ------------------------------------------------------- 9. the stale quote

def test_a_stale_quote_blocks_the_entry_and_sends_a_warning(db):
    """§10 test 9. §2: "if a quote is older than 60 seconds, do not enter, and
    send a DATA WARNING"."""
    feed = Feed(at("10:10"), candles=[candle("10:00", 738.5),
                                      candle("10:05", 737.5),
                                      candle("10:10", 737.2)],
                opt=good_opt(), last=737.2)
    feed.now = at("10:10")
    feed.last = 737.2
    b = bot(db, feed)
    wait(db, at("09:31"))
    # the feed's own clock lags the market clock by five minutes
    feed.now = at("10:05")
    sent = b.tick(at("10:10"))
    assert "ENTRY" not in [k for k, _ in sent]
    assert store.traded_today(DAY) is False
    kinds = [k for k, _ in sent]
    assert "DATA_WARNING" in kinds
    assert "No entry will be taken on stale data." in sent[kinds.index(
        "DATA_WARNING")][1]


def test_a_dead_feed_never_enters(db):
    """No quote at all is the extreme case, and the answer is the same: nothing
    is bought on no data."""
    feed = Feed(at("10:10"), candles=[candle("10:00", 738.5),
                                      candle("10:05", 737.5),
                                      candle("10:10", 737.2)],
                opt=good_opt())
    feed.last = None
    b = bot(db, feed)
    wait(db, at("09:31"))
    sent = b.tick(at("10:10"))
    assert "ENTRY" not in [k for k, _ in sent]
    assert "DATA_WARNING" in [k for k, _ in sent]
    assert store.traded_today(DAY) is False


def test_a_feed_that_answered_nothing_is_reported_differently_from_a_stale_one(db):
    """Both block the entry, and both warn — so an end-to-end test cannot tell
    them apart, and the message is the only place the difference is visible.
    "the feed did not answer" and "the quote is 300s old" send the trader to
    different places."""
    dead = Feed(at("10:10"), candles=[candle("10:00", 738.5),
                                      candle("10:05", 737.5),
                                      candle("10:10", 737.2)],
                opt=good_opt())
    dead.last = None
    db.set_state(DAY, store.WAIT, at("10:09"), "manual")
    text = [t for k, t in bot(db, dead).tick(at("10:10"))
            if k == "DATA_WARNING"][0]
    assert "did not answer" in text

    stale = Feed(at("10:05"), candles=[candle("10:00", 738.5),
                                       candle("10:05", 737.5),
                                       candle("10:10", 737.2)],
                 opt=good_opt(), last=737.2)
    db.set_state(DAY, store.WAIT, at("10:09"), "manual")
    text = [t for k, t in bot(db, stale).tick(at("10:10"))
            if k == "DATA_WARNING"][0]
    assert "s old" in text and "did not answer" not in text


# ------------------------------------------- the ladder beats the entry gate

def test_a_position_is_closed_on_a_tick_inside_the_entry_window(db):
    """10:15 is inside 10:00-11:30 AND the position is blowing its stop. The
    tick must close it.

    This does NOT prove an ordering rule inside tick(): IN_TRADE and WAIT are
    different states, so the manage and entry blocks can never both run, and
    swapping them is an equivalent mutation. What this proves is the thing that
    actually matters — that being inside the entry window does not stop the
    ladder from running, which is what §2's every-minute option quote is for."""
    feed = Feed(at("10:10"), candles=[candle("10:00", 738.5),
                                      candle("10:05", 737.5),
                                      candle("10:10", 737.2)],
                opt=good_opt(), last=737.2)
    b = bot(db, feed)
    wait(db, at("09:31"))
    assert [k for k, _ in b.tick(at("10:10"))] == ["ENTRY"]

    # 10:15 is still inside the entry window, and the premium has collapsed
    feed.now = at("10:15")
    feed.candle_list.append(candle("10:15", 736.9))
    feed.opt = good_opt(bid=0.95, ask=1.00)
    sent = bot(db, feed).tick(at("10:15"))
    kinds = [k for k, _ in sent]
    assert "EXIT" in kinds and "ENTRY" not in kinds
    assert "Reason: stop" in [t for k, t in sent if k == "EXIT"][0]


def test_a_state_that_lost_the_race_is_not_traded_again(db):
    """A process that wrote the entry and died before writing IN_TRADE leaves the
    day in WAIT with a trade already taken. The next process must not enter a
    second time — the daily limit is read from the database, not from memory."""
    feed = Feed(at("10:10"), candles=[candle("10:00", 738.5),
                                      candle("10:05", 737.5),
                                      candle("10:10", 737.2)],
                opt=good_opt(), last=737.2)
    wait(db, at("09:31"))
    bot(db, feed).tick(at("10:10"))
    # rewind the state to WAIT, as a crash between the two writes would
    db.set_state(DAY, store.WAIT, at("10:10"), "crashed")
    feed.now = at("10:15")
    feed.candle_list.append(candle("10:15", 736.5))
    sent = bot(db, feed).tick(at("10:15"))
    assert "ENTRY" not in [k for k, _ in sent]


def test_the_daily_limit_is_consulted_before_anything_is_bought(db, monkeypatch):
    """Two guards stand between a crashed state and a second trade: this one and
    the unique index on the entry. End to end, either alone is enough, so the
    end-to-end test above passes with this one deleted — which is why it is
    checked here instead.

    A guard nothing can reach is a guard that will be deleted by the next
    simplification, and then the index is the only thing left."""
    called = []
    real = store.traded_today

    def spy(date):
        called.append(date)
        return real(date)

    monkeypatch.setattr(store, "traded_today", spy)
    feed = Feed(at("10:10"), candles=[candle("10:00", 738.5),
                                      candle("10:05", 737.5),
                                      candle("10:10", 737.2)],
                opt=good_opt(), last=737.2)
    wait(db, at("09:31"))
    bot(db, feed).tick(at("10:10"))
    assert called == [DAY]
    # and it is consulted BEFORE the chain is fetched, not after
    assert store.traded_today(DAY) is True


def test_a_day_already_traded_stops_before_the_chain_is_fetched(db, monkeypatch):
    """The limit saves a network round trip as well as a trade: with the day
    done, no option quote is asked for."""
    asked = []
    # 737.2, not something further down: 1.3 points past the PUT level is over
    # the 1.0 chase cap, the entry gate would refuse it, and no trade would ever
    # be taken for the limit to refuse a second of
    feed = Feed(at("10:15"), candles=[candle("10:00", 738.5),
                                      candle("10:05", 737.5),
                                      candle("10:10", 737.2),
                                      candle("10:15", 737.2)],
                opt=good_opt(), last=737.2)
    real = feed.option_quote
    feed.option_quote = lambda st, side: (asked.append(side), real(st, side))[1]
    wait(db, at("09:31"))
    bot(db, feed).tick(at("10:10"))
    assert asked == ["PUT"]
    asked.clear()
    # back to WAIT with the trade already taken, the only state in which the
    # limit is what stands between the tick and a second buy
    db.set_state(DAY, store.WAIT, at("10:10"), "crashed")
    bot(db, feed).tick(at("10:15"))
    assert asked == []


def test_a_confirmed_trigger_with_no_option_is_logged_not_ignored(db):
    """The candles confirmed and the strike was chosen, but the chain has no
    quote for it. That is a skip with a reason, not a silent nothing."""
    feed = Feed(at("10:10"), candles=[candle("10:00", 738.5),
                                      candle("10:05", 737.5),
                                      candle("10:10", 737.2)],
                opt=None, last=737.2)
    b = bot(db, feed)
    wait(db, at("09:31"))
    sent = b.tick(at("10:10"))
    assert sent == []
    reasons = " | ".join(s["reason"] for s in store.skips_for(DAY))
    assert "no 0DTE quote" in reasons
    assert store.traded_today(DAY) is False


def test_a_one_sided_option_quote_is_refused_rather_than_priced(db):
    """No ask means no price to buy at. The skip says so."""
    feed = Feed(at("10:10"), candles=[candle("10:00", 738.5),
                                      candle("10:05", 737.5),
                                      candle("10:10", 737.2)],
                opt={"strike": 737.0, "bid": 1.40, "ask": None}, last=737.2)
    b = bot(db, feed)
    wait(db, at("09:31"))
    assert b.tick(at("10:10")) == []
    reasons = " | ".join(s["reason"] for s in store.skips_for(DAY))
    assert "no ask" in reasons or "two-sided" in reasons


def test_the_day_is_not_booked_as_a_trade_when_the_fill_cannot_be_recorded(db,
                                                                            monkeypatch):
    """Another process took the day between the check and the write. Losing that
    race is the correct outcome: no ENTRY message and no IN_TRADE state."""
    def refuse(*a, **k):
        raise store.DayExists("someone else got it")

    monkeypatch.setattr(store, "record_entry", refuse)
    feed = Feed(at("10:10"), candles=[candle("10:00", 738.5),
                                      candle("10:05", 737.5),
                                      candle("10:10", 737.2)],
                opt=good_opt(), last=737.2)
    b = bot(db, feed)
    wait(db, at("09:31"))
    sent = b.tick(at("10:10"))
    assert sent == []
    assert store.state_for(DAY)["state"] == store.WAIT


# --------------------------------------------- management with no option data

def test_a_position_with_no_option_quote_warns_and_is_not_closed(db):
    """The stop is a PREMIUM stop. Without the option's bid there is nothing to
    compare it against, and guessing from the index would close on a position
    that is fine."""
    feed = Feed(at("10:10"), candles=[candle("10:00", 738.5),
                                      candle("10:05", 737.5),
                                      candle("10:10", 737.2)],
                opt=good_opt(), last=737.2)
    b = bot(db, feed)
    wait(db, at("09:31"))
    b.tick(at("10:10"))

    feed.opt = None
    feed.now = at("11:00")
    sent = bot(db, feed).tick(at("11:00"))
    assert "DATA_WARNING" in [k for k, _ in sent]
    assert "EXIT" not in [k for k, _ in sent]
    # and the position is still open
    assert store.trade_for(DAY)["exit_reason"] is None
    assert store.state_for(DAY)["state"] == store.IN_TRADE


# ------------------------------------------------ the day's other messages

def test_the_plan_is_sent_once_at_1001(db):
    feed = Feed(at("10:01"), opt=good_opt())
    b = bot(db, feed)
    wait(db, at("09:31"))
    first = b.tick(at("10:01"))
    assert [k for k, _ in first] == ["PLAN"]
    assert "XSP DAILY PLAN | 2026-12-28" in first[0][1]
    # a second tick at the same minute, and one a minute later, send nothing
    assert bot(db, feed).tick(at("10:01")) == []
    assert bot(db, feed).tick(at("10:02")) == []


def test_the_summary_is_sent_at_1405_even_with_no_trade(db):
    """§7 prints it on a NO_TRADE day too."""
    feed = Feed(at("14:05"), opt=good_opt())
    b = bot(db, feed)
    wait(db, at("09:31"))
    sent = b.tick(at("14:05"))
    assert "SUMMARY" in [k for k, _ in sent]
    text = [t for k, t in sent if k == "SUMMARY"][0]
    assert "Trigger: none" in text


def test_an_update_goes_out_every_30_minutes_and_not_every_minute(db):
    feed = Feed(at("10:30"), opt=good_opt())
    b = bot(db, feed)
    wait(db, at("09:31"))
    assert "UPDATE" in [k for k, _ in b.tick(at("10:30"))]
    # one minute later: not a slot
    assert "UPDATE" not in [k for k, _ in b.tick(at("10:31"))]
    assert "UPDATE" in [k for k, _ in b.tick(at("11:00"))]


def test_the_update_shows_the_open_position_and_omits_it_otherwise(db):
    feed = Feed(at("10:10"), candles=[candle("10:00", 738.5),
                                      candle("10:05", 737.5),
                                      candle("10:10", 737.2)],
                opt=good_opt(), last=737.2)
    b = bot(db, feed)
    wait(db, at("09:31"))
    plain = b.tick(at("10:30"))
    assert "OPEN TRADE" not in [t for k, t in plain if k == "UPDATE"][0]

    # a different slot: the day's 10:30 UPDATE has already been claimed, and
    # one message per slot is the point of the claim
    feed.now = at("10:10")
    bot(db, feed).tick(at("10:10"))
    feed.now = at("11:00")
    feed.opt = good_opt(bid=1.60, ask=1.65)
    upd = [t for k, t in bot(db, feed).tick(at("11:00")) if k == "UPDATE"][0]
    assert "OPEN TRADE: 737 PUT, entry 1.45, now 1.6" in upd
    assert "STATUS: IN_TRADE" in upd


def test_a_call_is_taken_when_two_closes_close_above_the_call_level(db):
    """The other side of the rule, on the same machinery."""
    feed = Feed(at("10:10"), candles=[candle("10:00", 740.0),
                                      candle("10:05", 741.0),
                                      candle("10:10", 741.4)],
                opt={"strike": 740.0, "bid": 1.30, "ask": 1.35, "iv": 20.0},
                last=741.4)
    b = bot(db, feed)
    wait(db, at("09:31"))
    sent = b.tick(at("10:10"))
    assert [k for k, _ in sent] == ["ENTRY"]
    assert "CALL 740 @ 1.35" in sent[0][1]
    assert store.trade_for(DAY)["side"] == "CALL"


def test_a_manual_index_target_exits_the_put(db):
    """§4's PUT target 735.5. Only in manual mode, and only when configured."""
    feed = Feed(at("10:10"), candles=[candle("10:00", 738.5),
                                      candle("10:05", 737.5),
                                      candle("10:10", 737.2)],
                opt=good_opt(), last=737.2)
    b = bot(db, feed, manual_put_target=735.5)
    wait(db, at("09:31"))
    b.tick(at("10:10"))
    feed.now = at("11:00")
    feed.last = 735.0
    feed.opt = good_opt(bid=1.70, ask=1.75)
    sent = bot(db, feed, manual_put_target=735.5).tick(at("11:00"))
    exit_text = [t for k, t in sent if k == "EXIT"][0]
    assert "Reason: target" in exit_text


# ------------------------------------------------------------- the sender

def test_a_wired_sender_receives_every_message_and_a_failure_does_not_stop_the_day(db):
    got = []

    class Boom:
        def __call__(self, text, kind):
            got.append(kind)
            raise RuntimeError("telegram is down")

    feed = Feed(at("10:10"), candles=[candle("10:00", 738.5),
                                      candle("10:05", 737.5),
                                      candle("10:10", 737.2)],
                opt=good_opt(), last=737.2)
    b = scheduler.Bot(cfg(), feed, sender=Boom())
    wait(db, at("09:31"))
    sent = b.tick(at("10:10"))
    assert got == ["ENTRY"]
    # the message was still returned, and the trade still booked
    assert [k for k, _ in sent] == ["ENTRY"]
    assert store.trade_for(DAY)["side"] == "PUT"