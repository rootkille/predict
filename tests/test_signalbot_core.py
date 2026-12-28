"""The rule engine: config validation, levels, entry, exit.

Spec §10 asks for nine acceptance tests replayed against recorded or made-up
candles. This file covers the ones that are pure logic (1, 2, 3, 6 and the
bias/level arithmetic); the ones that need a clock, a restart or a Telegram
stub are in test_signalbot_run.py.

The candles here are made up, as the spec permits. PUT level 737.8, CALL level
740.6 — the Dec 28 example in spec §4 — so the numbers read like the example
rather than like abstractions.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from predict.signalbot import config as cfgmod
from predict.signalbot import levels as lv
from predict.signalbot import rules

ET = ZoneInfo("America/New_York")
PUT_LEVEL, CALL_LEVEL = 737.8, 740.6


def at(hhmm, day=28):
    h, m = (int(x) for x in hhmm.split(":"))
    return datetime(2026, 12, day, h, m, tzinfo=ET)


def cfg(**over):
    base = {"level_mode": "manual", "manual_put_level": PUT_LEVEL,
            "manual_call_level": CALL_LEVEL}
    base.update(over)
    return cfgmod.build(base)


def bar(ts, close, spread=0.0):
    """One 5-min candle. open/high/low are derived so a test never has to
    hand-maintain four numbers that must agree."""
    return (ts, close, close + spread / 2, close - spread / 2, close)


def put_confirms():
    """Candles that DO confirm a PUT: the last `confirm_candles` closes all
    below the PUT level. Used by the money-gate tests, which must be about
    spread and cost only — a 2-bar fixture whose first close is above the level
    never reaches the gate at all and passes for the wrong reason."""
    return [bar(at("10:00"), 738.0), bar(at("10:05"), 737.5),
            bar(at("10:10"), 737.0)]


def quote(last=737.0, bid=1.40, ask=1.45, ts=None, now=None):
    """Default premium is deliberately inside every money gate: spread 0.05
    (max 0.10) and cost $145 (max $150). A helper that starts out blowing a cap
    makes every timing test pass for the wrong reason."""
    return {"last": last, "bid": bid, "ask": ask,
            "ts": ts if ts is not None else (now or datetime.now(ET))}


# ------------------------------------------------------------------- config


def test_every_threshold_the_spec_names_is_in_config():
    """Spec §3: "Keep every one of them in config." A threshold that is a
    literal inside rules.py cannot be tuned without a code change."""
    c = cfgmod.build()
    for key in ("timezone", "mode", "level_mode", "manual_put_level",
                "manual_call_level", "entry_start", "entry_end", "hard_exit",
                "confirm_candles", "max_chase_points", "max_spread_usd",
                "max_cost_usd", "stop_pct", "target_pct", "contracts",
                "max_trades_per_day", "quote_max_age_sec"):
        assert key in c.as_dict(), f"{key} is not in config"
    # and the spec's own values, not invented ones
    assert c["entry_start"] == "10:00" and c["entry_end"] == "11:30"
    assert c["hard_exit"] == "14:00"
    assert c["confirm_candles"] == 2
    assert c["max_chase_points"] == 1.0
    assert c["max_spread_usd"] == 0.10
    assert c["max_cost_usd"] == 150.0
    assert c["stop_pct"] == -30.0 and c["target_pct"] == 40.0
    assert c["contracts"] == 1
    assert c["max_trades_per_day"] == 1
    assert c["quote_max_age_sec"] == 60


def test_mode_is_paper_and_nothing_else():
    """§1: placing real orders is out of scope. v1 allows only `paper`."""
    assert cfgmod.build()["mode"] == "paper"
    with pytest.raises(cfgmod.ConfigError, match="real"):
        cfgmod.build({"mode": "live"})


def test_a_bad_time_string_fails_at_boot_not_at_ten():
    with pytest.raises(cfgmod.ConfigError, match="entry_start"):
        cfgmod.build({"entry_start": "25:00"})


def test_manual_mode_without_a_level_refuses_to_start():
    """A bot in manual mode with no level can never trade and would sit silent
    all day. Better to say so at boot."""
    with pytest.raises(cfgmod.ConfigError, match="manual"):
        cfgmod.build({"level_mode": "manual", "manual_put_level": None,
                      "manual_call_level": None})


def test_an_entry_window_inside_the_opening_range_is_rejected():
    """The trigger compares against the opening range, so a window that opens
    before the range closes trades on a level still forming."""
    with pytest.raises(cfgmod.ConfigError, match="opening range"):
        cfgmod.build({"entry_start": "09:00"})


def test_an_entry_window_that_closes_after_hard_exit_is_rejected():
    with pytest.raises(cfgmod.ConfigError, match="hard_exit"):
        cfgmod.build({"entry_end": "14:30"})


def test_confirm_candles_below_one_is_rejected():
    """§10 test 1 is "one close below the PUT level: no entry". confirm_candles
    of 0 or less would make that test meaningless."""
    with pytest.raises(cfgmod.ConfigError, match="confirm_candles"):
        cfgmod.build({"confirm_candles": 0})


def test_a_non_negative_stop_and_a_non_positive_target_are_rejected():
    """stop_pct is a LOSS limit and target_pct a GAIN limit. A positive stop
    would set the floor above the entry and stop every trade at once."""
    with pytest.raises(cfgmod.ConfigError, match="stop_pct"):
        cfgmod.build({"stop_pct": 30.0})
    with pytest.raises(cfgmod.ConfigError, match="target_pct"):
        cfgmod.build({"target_pct": 0.0})


def test_a_negative_limit_is_rejected():
    """max_spread_usd of -1 would skip every quote, which is a silent way of
    turning the bot off rather than a number anyone meant."""
    for key in ("max_chase_points", "max_spread_usd", "max_cost_usd",
                "quote_max_age_sec", "max_trades_per_day"):
        with pytest.raises(cfgmod.ConfigError, match=key):
            cfgmod.build({key: -1})


def test_an_empty_entry_window_is_rejected():
    with pytest.raises(cfgmod.ConfigError, match="empty"):
        cfgmod.build({"entry_start": "11:30", "entry_end": "10:00"})


def test_zero_contracts_is_rejected():
    """Zero contracts would fill at a price nobody paid and log a P/L of zero."""
    with pytest.raises(cfgmod.ConfigError, match="contracts"):
        cfgmod.build({"contracts": 0})


# -------------------------------------------------------------------- levels


def test_the_opening_range_is_the_low_and_high_of_the_window():
    bars = [(at("09:30"), 738.0, 739.0), (at("09:35"), 736.5, 738.2),
            (at("09:40"), 737.0, 738.9), (at("09:45"), 736.9, 737.5),
            (at("09:50"), 737.2, 738.1), (at("09:55"), 737.4, 738.0)]
    r = lv.opening_range(bars)
    assert r["low"] == 736.5 and r["high"] == 739.0
    assert r["mid"] == 737.75
    assert r["bars"] == 6


def test_an_ohlc_bar_is_read_by_low_and_high_not_by_open_and_high():
    """The full (ts, open, high, low, close) shape rules.evaluate uses. Reading
    index 1 would take the OPEN as the low: this candle opens at 739.0 and dips
    to 736.0, so a misread range would put the PUT level 3 points too high and
    trigger on a trade that never broke down."""
    ohlc = [(at("09:35"), 739.0, 739.2, 736.0, 736.5)]
    r = lv.opening_range(ohlc)
    assert r["low"] == 736.0 and r["high"] == 739.2
    # and the triple shape still works, so both feeds are supported
    r3 = lv.opening_range([(at("09:35"), 736.0, 739.2)])
    assert r3["low"] == 736.0 and r3["high"] == 739.2


def test_a_bar_outside_the_window_does_not_widen_it():
    bars = [(at("09:55"), 737.4, 738.0), (at("10:00"), 730.0, 745.0)]
    r = lv.opening_range(bars)
    assert r["bars"] == 1
    assert r["high"] == 738.0     # the 10:00 candle is NOT in the range


def test_an_empty_opening_range_is_not_a_level():
    """A missing low must not read as zero and hand the bot a free PUT trigger."""
    r = lv.opening_range([])
    assert r["low"] is None and r["high"] is None
    assert lv.resolve(cfgmod.build(), r)["ready"] is False


def test_expected_range_is_information_and_uses_the_daily_sigma():
    """open x (1 +/- VIX1D/100/sqrt(252)). VIX1D is annualised 1-day vol, so
    the division by sqrt(252) is what makes it a one-day number."""
    r = lv.expected_range(740.0, 15.0)
    import math
    sigma = 15.0 / 100.0 / math.sqrt(252.0)
    assert r["low"] == round(740.0 * (1 - sigma), 2)
    assert r["high"] == round(740.0 * (1 + sigma), 2)
    assert r["sigma_pct"] == pytest.approx(sigma * 100, abs=1e-3)


def test_bias_is_display_only_and_needs_both_agreements():
    mid = (PUT_LEVEL + CALL_LEVEL) / 2      # 739.2
    assert lv.bias(736.0, 738.0, mid) == "PUT"    # below close, below mid
    assert lv.bias(742.0, 738.0, mid) == "CALL"   # above both
    # below the close but ABOVE the mid is neither
    assert lv.bias(738.5, 738.0, mid) == "NEUTRAL"
    # and above the close but below the mid
    assert lv.bias(739.0, 738.0, mid) == "NEUTRAL"


def test_bias_is_neutral_when_any_input_is_missing():
    assert lv.bias(None, 738.0, 739.2) == "NEUTRAL"
    assert lv.bias(736.0, None, 739.2) == "NEUTRAL"


# ---------------------------------------------------------------- entry timing


def test_spec10_6_a_trigger_at_1135_is_outside_the_window():
    """§10 test 6. The window is 10:00-11:30 inclusive."""
    c = cfg()
    assert rules.in_entry_window(at("11:30"), c) is True
    assert rules.in_entry_window(at("11:35"), c) is False
    assert rules.in_entry_window(at("09:59"), c) is False
    assert rules.in_entry_window(at("10:00"), c) is True


def test_spec10_1_one_close_below_the_put_level_is_no_entry():
    """§10 test 1. One confirming close is not a confirmation."""
    c = cfg()
    bars = [bar(at("10:00"), 738.0), bar(at("10:05"), 737.0)]
    d = rules.evaluate(c, bars=bars, quote=quote(737.0, now=at("10:05")),
                       levels=lv.resolve(c, {}), trades_today=0, now=at("10:05"))
    # spelled out, because "confirmed" alone would also match a bot that had
    # decided the one close WAS the confirmation
    assert d.ok is False and "no side confirmed" in d.reason


def test_spec10_2_two_closes_below_gives_one_put_entry():
    """§10 test 2. confirm_candles is 2."""
    c = cfg()
    bars = [bar(at("10:00"), 738.0), bar(at("10:05"), 737.4),
            bar(at("10:10"), 737.0)]
    now = at("10:10")
    d = rules.evaluate(c, bars=bars, quote=quote(737.0, now=now),
                       levels=lv.resolve(c, {}), trades_today=0, now=now)
    assert d.ok is True
    assert d.side == "PUT"
    assert d.reason == "clear"


def test_a_call_needs_two_closes_above_its_level():
    c = cfg()
    bars = [bar(at("10:00"), 740.0), bar(at("10:05"), 741.0),
            bar(at("10:10"), 741.5)]
    now = at("10:10")
    d = rules.evaluate(c, bars=bars, quote=quote(741.5, now=now),
                       levels=lv.resolve(c, {}), trades_today=0, now=now)
    assert d.ok is True and d.side == "CALL"


def test_one_candle_when_two_are_required_is_not_a_confirmation():
    """The guard that makes spec §10 test 1 true for a reason other than luck.

    With one bar in hand, `closes[-2:]` still returns a list — of one element —
    and `all()` over a single below-level close is True. So the "last n closes"
    slice alone would let a bot enter on its very first candle. The length guard
    is what stops it, and it is only reachable when the feed has fewer bars than
    confirm_candles."""
    c = cfg()
    one = [bar(at("10:05"), 737.0)]
    now = at("10:05")
    d = rules.evaluate(c, bars=one, quote=quote(737.0, now=now),
                       levels=lv.resolve(c, {}), trades_today=0, now=now)
    assert d.ok is False and "no side confirmed" in d.reason
    # the helper agrees, and does so for both sides
    assert rules.confirmed([737.0], "PUT", PUT_LEVEL, 2) is False
    assert rules.confirmed([741.0], "CALL", CALL_LEVEL, 2) is False


def test_an_evaluation_outside_the_window_is_refused_before_anything_else():
    """The window check has to be the FIRST thing evaluate does — a stale quote
    or an unconfirmed side must not be able to mask it, and a trade at 13:00
    must not be considered at all."""
    c = cfg()
    bars = put_confirms()
    now = at("11:35")
    d = rules.evaluate(c, bars=bars, quote=quote(737.0, ts=now, now=now),
                       levels=lv.resolve(c, {}), trades_today=0, now=now)
    assert d.ok is False and "outside the entry window" in d.reason


def test_both_sides_unconfirmed_is_reported_as_such():
    c = cfg()
    bars = [bar(at("10:00"), 739.0), bar(at("10:05"), 739.2)]
    now = at("10:05")
    d = rules.evaluate(c, bars=bars, quote=quote(739.2, now=now),
                       levels=lv.resolve(c, {}), trades_today=0, now=now)
    assert d.ok is False and d.skip


# ------------------------------------------------------------------- the skips


def test_spec10_3_a_spread_of_015_is_skipped_and_logged():
    """§10 test 3. max_spread_usd is 0.10, so 0.15 skips — and the reason is
    the reason, not a generic failure."""
    c = cfg()
    bars = put_confirms()
    now = bars[-1][0]
    d = rules.evaluate(c, bars=bars, quote=quote(737.0, bid=1.45, ask=1.60,
                                                 now=now),
                       levels=lv.resolve(c, {}), trades_today=0, now=now)
    assert d.ok is False and d.skip
    assert "spread" in d.reason and "0.15" in d.reason


def test_a_quote_more_than_a_minute_old_does_not_enter():
    """§2: "if a quote is older than 60 seconds, do not enter"."""
    c = cfg()
    bars = put_confirms()
    now = bars[-1][0]
    stale = quote(737.0, ts=now - timedelta(seconds=61), now=now)
    d = rules.evaluate(c, bars=bars, quote=stale, levels=lv.resolve(c, {}),
                       trades_today=0, now=now)
    assert d.ok is False and "old" in d.reason
    fresh = quote(737.0, ts=now - timedelta(seconds=59), now=now)
    assert rules.evaluate(c, bars=bars, quote=fresh, levels=lv.resolve(c, {}),
                          trades_today=0, now=now).ok is True


def test_an_iso_string_timestamp_is_aged_like_a_datetime():
    """The timestamp arrives as a datetime in-process and as an ISO string
    through JSON. A TypeError here would land inside the entry path and read as
    "no decision" rather than as the crash it is."""
    now = at("10:05")
    q = {"ts": (now - timedelta(seconds=90)).isoformat()}
    assert rules.quote_age_sec(q, now) == 90.0
    fresh = {"ts": now.isoformat()}
    assert rules.quote_age_sec(fresh, now) == 0.0


def test_an_unparseable_or_naive_timestamp_is_stale_not_fatal():
    """A naive stamp has an unknown offset against an aware `now`: guessing its
    zone could turn a five-hour-old price into a fresh one."""
    now = at("10:05")
    assert rules.quote_age_sec({"ts": "not a time"}, now) is None
    naive = (now - timedelta(seconds=90)).replace(tzinfo=None)
    assert rules.quote_age_sec({"ts": naive}, now) is None


def test_a_quote_with_no_timestamp_is_stale_not_fresh():
    """The fail-safe direction: an unknown age must not be read as a fresh one."""
    c = cfg()
    bars = [bar(at("10:00"), 738.0), bar(at("10:05"), 737.0)]
    now = at("10:05")
    # priced within every money cap, but the timestamp is gone — so "no
    # timestamp" can only be the reason if the staleness check is reached
    d = rules.entry_gate(c, price=737.0,
                         quote={"last": 737.0, "bid": 1.40, "ask": 1.45},
                         level=PUT_LEVEL, side="PUT", trades_today=0, now=now)
    assert d.ok is False and "timestamp" in d.reason


def test_a_second_trade_the_same_day_is_refused():
    """§5: "a trade was already taken today" skips, and max_trades_per_day is
    1. A skipped trigger does NOT consume the day, so this is about a real one."""
    c = cfg()
    bars = [bar(at("10:00"), 738.0), bar(at("10:05"), 737.4),
            bar(at("10:10"), 737.0)]
    now = at("10:10")
    d = rules.evaluate(c, bars=bars, quote=quote(737.0, now=now),
                       levels=lv.resolve(c, {}), trades_today=1, now=now)
    assert d.ok is False and "already traded" in d.reason


def test_chasing_more_than_a_point_past_the_level_is_refused():
    c = cfg()
    now = at("10:05")
    # PUT level 737.8, price 736.5 is 1.30 past it
    d = rules.entry_gate(c, price=736.5, quote=quote(736.5, now=now),
                         level=PUT_LEVEL, side="PUT", trades_today=0, now=now)
    assert d.ok is False and "chased" in d.reason
    # 737.2 is 0.60 past it — inside
    d2 = rules.entry_gate(c, price=737.2, quote=quote(737.2, now=now),
                          level=PUT_LEVEL, side="PUT", trades_today=0, now=now)
    assert d2.ok is True


def test_the_cost_cap_is_ask_times_100_times_contracts():
    c = cfg()
    now = at("10:05")
    # ask 1.60 x 100 x 1 = $160 > max_cost_usd 150
    d = rules.entry_gate(c, price=737.0, quote=quote(737.0, bid=1.55, ask=1.60,
                                                     now=now),
                         level=PUT_LEVEL, side="PUT", trades_today=0, now=now)
    assert d.ok is False and "cost" in d.reason
    # ask 1.40 x 100 = $140, inside
    d2 = rules.entry_gate(c, price=737.0, quote=quote(737.0, bid=1.35, ask=1.40,
                                                      now=now),
                          level=PUT_LEVEL, side="PUT", trades_today=0, now=now)
    assert d2.ok is True


def test_a_one_sided_quote_is_refused_rather_than_traded():
    """No bid means no way to know the spread, and no way to sell."""
    c = cfg()
    now = at("10:05")
    d = rules.entry_gate(c, price=737.0, quote={"last": 737.0, "ask": 1.5,
                                                "ts": now},
                         level=PUT_LEVEL, side="PUT", trades_today=0, now=now)
    assert d.ok is False and "two-sided" in d.reason


def test_the_first_skip_that_fires_is_the_reason_recorded():
    """Both the spread and the cost cap are blown here. The spec lists the
    spread third and the cost fourth, so the spread is the more fundamental
    complaint and must be the one logged."""
    c = cfg()
    now = at("10:05")
    d = rules.entry_gate(c, price=737.0, quote=quote(737.0, bid=1.0, ask=2.0,
                                                     now=now),
                         level=PUT_LEVEL, side="PUT", trades_today=0, now=now)
    assert "spread" in d.reason


# ---------------------------------------------------------------------- exits


def position(side="PUT", entry=1.50, level=PUT_LEVEL):
    return {"side": side, "entry": entry, "level": level}


def test_spec10_4_a_premium_drop_of_30pct_exits_with_reason_stop():
    """§10 test 4. entry 1.50, stop -30% -> 1.05."""
    c = cfg()
    d = rules.exit_decision(c, position=position(), bid=1.05, last_close=737.0,
                            price=737.0, now=at("11:00"))
    assert d is not None and d.reason == "stop"
    assert rules.premium_stop_price(1.50, c) == 1.05
    # 1.06 holds
    assert rules.exit_decision(c, position=position(), bid=1.06,
                               last_close=737.0, price=737.0,
                               now=at("11:00")) is None


def test_a_close_back_across_the_level_exits_with_reason_level():
    c = cfg()
    # a PUT taken below 737.8; a close back ABOVE it invalidates
    d = rules.exit_decision(c, position=position(), bid=1.40, last_close=738.5,
                            price=738.5, now=at("11:00"))
    assert d is not None and d.reason == "level"
    # still below: holds
    assert rules.exit_decision(c, position=position(), bid=1.40,
                               last_close=737.0, price=737.0,
                               now=at("11:00")) is None


def test_a_call_is_invalidated_by_a_close_back_below():
    c = cfg()
    d = rules.exit_decision(c, position=position(side="CALL", entry=1.50,
                                                 level=CALL_LEVEL),
                            bid=1.40, last_close=739.0, price=739.0,
                            now=at("11:00"))
    assert d is not None and d.reason == "level"


def test_the_premium_target_exits_with_reason_target():
    c = cfg()
    assert rules.target_price(1.50, c) == 2.10     # +40%
    d = rules.exit_decision(c, position=position(), bid=2.10, last_close=736.0,
                            price=736.0, now=at("11:00"))
    assert d is not None and d.reason == "target"


def test_the_manual_index_target_exits_a_put():
    """§4's manual targets. PUT 735.5."""
    c = cfg(manual_put_target=735.5)
    d = rules.exit_decision(c, position=position(), bid=1.60, last_close=735.0,
                            price=735.0, now=at("11:00"))
    assert d is not None and d.reason == "target"
    # and it does nothing without a configured target
    c2 = cfg()
    assert rules.exit_decision(c2, position=position(), bid=1.60,
                               last_close=735.0, price=735.0,
                               now=at("11:00")) is None


def test_spec10_5_a_position_still_open_at_1400_exits_with_reason_time():
    """§10 test 5. hard_exit is 14:00."""
    c = cfg()
    d = rules.exit_decision(c, position=position(), bid=1.50, last_close=737.0,
                            price=737.0, now=at("14:00"))
    assert d is not None and d.reason == "time"
    assert rules.exit_decision(c, position=position(), bid=1.50,
                               last_close=737.0, price=737.0,
                               now=at("13:59")) is None


def test_the_premium_stop_outranks_the_level_stop():
    """The spec's ladder is ordered and a gap can blow through two rungs. It
    must report `stop`, not `level`, because that is the one that cost money."""
    c = cfg()
    d = rules.exit_decision(c, position=position(), bid=0.90, last_close=739.0,
                            price=739.0, now=at("11:00"))
    assert d.reason == "stop"


def test_the_target_outranks_the_time_exit():
    """Filling the target at 14:01 is a target, not a time exit."""
    c = cfg()
    d = rules.exit_decision(c, position=position(), bid=2.20, last_close=736.0,
                            price=736.0, now=at("14:01"))
    assert d.reason == "target"


def test_no_position_means_no_exit():
    assert rules.exit_decision(cfg(), position=None, bid=1.0, last_close=737.0,
                               price=737.0, now=at("14:00")) is None


# ------------------------------------------------------------------- strikes


def test_the_strike_is_the_nearest_to_price():
    assert rules.strike_nearest(737.4, [735.0, 737.0, 740.0]) == 737.0
    assert rules.strike_nearest(738.6, [737.0, 740.0]) == 740.0
    assert rules.strike_nearest(738.5, [737.0, 740.0]) in (737.0, 740.0)
    assert rules.strike_nearest(None, [737.0]) is None
    assert rules.strike_nearest(737.0, []) is None


# -------------------------------------------------------------------- the P/L


def test_paper_pl_is_on_points_times_100_times_contracts():
    """Index points are not dollars: a point of premium is $100 per contract."""
    p = rules.pnl(1.50, 1.20, 1)
    assert p["pnl_usd"] == -30.0
    assert p["pnl_pct"] == -20.0
    assert rules.pnl(1.50, 2.10, 2)["pnl_usd"] == 120.0


def test_a_flat_exit_loses_nothing():
    assert rules.pnl(1.50, 1.50, 1)["pnl_usd"] == 0.0