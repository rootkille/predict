"""The messages — spec §7, checked line by line against the spec's templates.

The templates are quoted in the spec, so these tests assert on the literal text
rather than on a summarised version of it. A message that says the right thing
in a different shape is still a misspelled spec.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from predict.signalbot import config as cfgmod
from predict.signalbot import messages as msg

ET = ZoneInfo("America/New_York")


def at(hhmm="10:01", day="2026-12-28"):
    y, m, d = (int(x) for x in day.split("-"))
    h, mi = (int(x) for x in hhmm.split(":"))
    return datetime(y, m, d, h, mi, tzinfo=ET)


def cfg(**over):
    base = {"level_mode": "manual", "manual_put_level": 737.8,
            "manual_call_level": 740.6}
    base.update(over)
    return cfgmod.build(base)


# ---------------------------------------------------------------------- PLAN


def test_the_plan_message_carries_every_line_the_spec_shows():
    text = msg.plan(at("10:01"), prev_close=738.10,
                    expected={"low": 733.2, "high": 742.9},
                    put_level=737.8, call_level=740.6, cfg=cfg())
    assert text.splitlines()[0] == "XSP DAILY PLAN | 2026-12-28"
    assert "10:01 ET | PAPER TRADE" in text
    assert "PREV CLOSE: 738.10" in text
    assert "EXPECTED RANGE: 733.20 - 742.90" in text
    assert "PUT below: 737.80" in text
    assert "CALL above: 740.60" in text
    assert "Entry window: 10:00 - 11:30" in text
    assert "Stop -30% | Target +40% | Exit 14:00" in text
    assert text.endswith("Not financial advice. Options can lose 100%.")


def test_the_plan_says_so_when_the_expected_range_is_missing():
    """§4's expected range needs VIX1D. Printing a blank or a zero range would
    read as "the market is expected not to move"."""
    text = msg.plan(at(), prev_close=738.1, expected=None, put_level=1,
                    call_level=2, cfg=cfg())
    assert "EXPECTED RANGE: unavailable" in text


def test_the_plan_reports_the_window_and_the_exits_from_config():
    """These come from config, not from literals in the message: §3 says every
    threshold stays in config, and a hard-coded "11:30" here would survive a
    config change and lie."""
    c = cfg(entry_start="10:15", entry_end="11:00", hard_exit="13:30")
    text = msg.plan(at(), prev_close=1, expected=None, put_level=1, call_level=2,
                    cfg=c)
    assert "Entry window: 10:15 - 11:00" in text
    assert "Exit 13:30" in text


# -------------------------------------------------------------------- UPDATE


def test_the_update_message_carries_every_line_the_spec_shows():
    text = msg.update(at("10:30"), price=736.90, prev_close=738.10,
                      high30=738.20, low30=736.40, state="WAIT", bias="PUT",
                      put_level=737.8, call_level=740.6,
                      action_line="watching for 2 closes below 737.80")
    lines = text.splitlines()
    assert lines[0] == "XSP UPDATE | 2026-12-28 | 10:30 ET"
    assert "PRICE: 736.90 (-0.16% vs prior close)" in text
    assert "LAST 30 MIN: High 738.20 / Low 736.40" in text
    assert "STATUS: WAIT" in text
    assert "BIAS: PUT" in text
    assert "PUT below: 737.80 | CALL above: 740.60" in text
    assert "ACTION: watching for 2 closes below 737.80" in text
    assert text.endswith("Not financial advice.")


def test_an_update_with_no_open_trade_omits_the_line_entirely():
    """§7: "Omit OPEN TRADE and NEWS when empty." A line reading "OPEN TRADE:
    none" is not an omission — it draws the reader to a trade that is not
    there."""
    text = msg.update(at("10:30"), price=736.9, prev_close=738.1, high30=1,
                      low30=1, state="WAIT", bias="NEUTRAL", put_level=1,
                      call_level=2, action_line="nothing")
    assert "OPEN TRADE" not in text
    assert "NEWS" not in text


def test_an_open_trade_line_shows_strike_side_entry_now_and_pl():
    text = msg.update(at("11:00"), price=736.0, prev_close=738.1, high30=1,
                      low30=1, state="IN_TRADE", bias="PUT", put_level=1,
                      call_level=2, action_line="holding",
                      trade={"strike": 737.0, "side": "PUT", "entry": 1.45,
                             "bid": 1.62, "pnl_pct": 11.7})
    assert ("OPEN TRADE: 737 PUT, entry 1.45, now 1.62, P/L +11.7%") in text


def test_a_news_line_appears_only_when_there_is_news():
    kw = dict(price=736.9, prev_close=738.1, high30=1, low30=1, state="WAIT",
              bias="NEUTRAL", put_level=1, call_level=2, action_line="nothing")
    assert "NEWS:" not in msg.update(at("11:30"), **kw)
    text = msg.update(at("11:30"), news="CPI cooler than expected", **kw)
    assert "NEWS: CPI cooler than expected" in text


def test_the_change_is_a_percentage_not_a_dollar_difference():
    """§7 writes "{change} vs prior close". The template's neighbours are
    percentages, so a dollar change here would read as 1.2% when it is $1.20."""
    text = msg.update(at("10:30"), price=745.0, prev_close=738.1, high30=1,
                      low30=1, state="WAIT", bias="CALL", put_level=1,
                      call_level=2, action_line="x")
    assert "+0.93%" in text


def test_a_missing_price_does_not_produce_a_number():
    text = msg.update(at("10:30"), price=None, prev_close=738.1, high30=None,
                      low30=None, state="WAIT", bias="NEUTRAL", put_level=1,
                      call_level=2, action_line="feed down")
    assert "PRICE: —" in text


# --------------------------------------------------------------- ENTRY / EXIT


def test_the_entry_alert_has_no_pl_line():
    """The position has not moved, so the only P/L available is the spread just
    paid. Printing it would report a loss at the moment of a good fill."""
    text = msg.entry_alert(at("10:05"), side="PUT", strike=737.0, premium=1.45,
                           reason="2 closes below 737.80")
    assert text.splitlines()[0] == "XSP PAPER ENTRY | 10:05 ET"
    assert "PUT 737 @ 1.45" in text
    assert "Reason: 2 closes below 737.80" in text
    assert "P/L" not in text


def test_the_exit_alert_carries_the_pl():
    text = msg.exit_alert(at("11:40"), side="PUT", strike=737.0, premium=1.62,
                          reason="target", pnl_usd=17.0, pnl_pct=11.7)
    assert text.splitlines()[0] == "XSP PAPER EXIT | 11:40 ET"
    assert "P/L: +17.00 (+11.7%)" in text


def test_a_losing_exit_keeps_its_minus_sign():
    text = msg.exit_alert(at("11:40"), side="PUT", strike=737.0, premium=1.00,
                          reason="stop", pnl_usd=-45.0, pnl_pct=-31.0)
    assert "P/L: -45.00 (-31.0%)" in text


# ------------------------------------------------------------------- SUMMARY


def test_the_summary_reports_the_trade_and_the_running_total():
    text = msg.summary(at("14:05"),
                       trade={"side": "PUT", "entry_ask": 1.45,
                              "exit_bid": 1.62, "exit_reason": "target",
                              "pnl_usd": 17.0, "pnl_pct": 11.7},
                       running={"trades": 4, "wins": 2, "total_pnl": -12.5})
    lines = text.splitlines()
    assert lines[0] == "XSP RESULT | 2026-12-28"
    assert "Trigger: PUT" in text
    assert "Entry/Exit: 1.45 -> 1.62 (target)" in text
    assert "P/L: $+17.00 (+11.7%)" in text
    assert "Running: 4 trades, 2 wins, total $-12.50" in text


def test_a_day_with_no_trade_still_gets_a_summary():
    """§7: SUMMARY prints at 14:05 "(also on NO_TRADE days)". A silent day and a
    dead bot look identical otherwise."""
    text = msg.summary(at("14:05"), trade=None, running=None)
    assert "Trigger: none" in text
    assert "no trade" in text
    assert "Running: 0 trades, 0 wins, total $+0.00" in text


def test_a_day_that_traded_and_was_skipped_reads_as_no_trigger():
    """A row exists but carries no side: the skip was logged, the trade was not
    taken, and §5 says a skip does not count as the day's trade."""
    text = msg.summary(at("14:05"), trade={"side": None}, running=None)
    assert "Trigger: none" in text


# -------------------------------------------------------------- DATA WARNING


def test_the_data_warning_explains_what_broke_and_when_data_was_good():
    text = msg.data_warning(at("10:35"), what="option chain fetch failed",
                            last_ok=at("10:30"))
    assert text.splitlines()[0] == "XSP DATA WARNING | 2026-12-28 | 10:35 ET"
    assert "option chain fetch failed" in text
    assert "last good data 5 min ago" in text
    assert "No entry will be taken on stale data." in text


def test_the_warning_is_throttled_to_once_every_15_minutes():
    """§7: "at most once per 15 min". An unthrottled warning during an outage
    would send one message a minute and bury the chat."""
    sent = at("10:30")
    assert msg.data_warning(at("10:40"), what="x", last_sent=sent) is None
    assert msg.data_warning(at("10:44"), what="x", last_sent=sent) is None
    text = msg.data_warning(at("10:45"), what="x", last_sent=sent)
    assert text is not None


def test_the_throttle_is_keyed_on_the_last_warning_not_on_the_last_good_data():
    """Data good until 10:30 and broken from 10:31: keying the cooldown on
    last_ok would put the 10:35 warning inside it and the trader would never
    hear that the feed died — the one message they need."""
    text = msg.data_warning(at("10:35"), what="x", last_ok=at("10:30"),
                            last_sent=None)
    assert text is not None and "last good data 5 min ago" in text


def test_a_first_ever_failure_is_not_throttled():
    """With no previous warning there is nothing to be inside a cooldown of, and
    the trader needs to know the feed has never worked."""
    text = msg.data_warning(at("09:35"), what="x", last_ok=None)
    assert text is not None and "no good data yet" in text


# ----------------------------------------------------------------- timetable


def test_the_update_timetable_is_every_30_minutes_to_1400():
    """§7: "every 30 min, 10:30 to 14:00"."""
    slots = msg.update_times(at(), cfg())
    assert [s.strftime("%H:%M") for s in slots] == [
        "10:30", "11:00", "11:30", "12:00", "12:30", "13:00", "13:30", "14:00"]


def test_the_timetable_follows_hard_exit_from_config():
    slots = msg.update_times(at(), cfg(hard_exit="12:30"))
    assert [s.strftime("%H:%M") for s in slots][-1] == "12:30"


def test_next_update_is_strictly_after_and_stops_at_the_end_of_day():
    c = cfg()
    assert msg.next_update(at("10:29"), c).strftime("%H:%M") == "10:30"
    assert msg.next_update(at("10:30"), c).strftime("%H:%M") == "11:00"
    assert msg.next_update(at("14:00"), c) is None


def test_the_update_window_matches_the_timetable():
    c = cfg()
    assert msg.in_update_window(at("10:29"), c) is False
    assert msg.in_update_window(at("10:30"), c) is True
    assert msg.in_update_window(at("14:00"), c) is True
    assert msg.in_update_window(at("14:01"), c) is False


def test_the_plan_and_summary_fire_on_the_minute_the_spec_names():
    c = cfg()
    assert msg.is_plan_time(at("10:01"), c) is True
    assert msg.is_plan_time(at("10:02"), c) is False
    assert msg.is_summary_time(at("14:05"), c) is True
    assert msg.is_summary_time(at("14:06"), c) is False


def test_plan_and_summary_times_are_configurable():
    c = cfg(plan_at="10:05", summary_at="14:10")
    assert msg.is_plan_time(at("10:05"), c) is True
    assert msg.is_plan_time(at("10:01"), c) is False
    assert msg.is_summary_time(at("14:10"), c) is True