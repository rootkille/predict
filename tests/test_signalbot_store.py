"""The day's state and the log — spec §6 and §8.

Spec §10 test 7 is the one that matters here: "restart while IN_TRADE: state is
restored, no duplicate trade". Everything else in this file exists to make that
test possible — the unique index on the day, and the fact that "have I traded
today" is a question answered from disk.

Each test runs against a throwaway database. tests/conftest.py snapshots the real
predictions/ directory, so a test that wrote to signalbot.db for real would fail
the run; the fixture below repoints DB_FILE and removes it afterwards.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from predict.signalbot import config as cfgmod
from predict.signalbot import paper, store

ET = ZoneInfo("America/New_York")
DAY = "2026-12-28"


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DB_FILE", tmp_path / "signalbot.db")
    yield store


def at(hhmm, day=DAY):
    y, m, d = (int(x) for x in day.split("-"))
    h, mi = (int(x) for x in hhmm.split(":"))
    return datetime(y, m, d, h, mi, tzinfo=ET)


def cfg(**over):
    base = {"level_mode": "manual", "manual_put_level": 737.8,
            "manual_call_level": 740.6}
    base.update(over)
    return cfgmod.build(base)


def opened(db):
    db.open_day(DAY, cfg(), {"put": 737.8, "call": 740.6}, at("09:31"))


# ------------------------------------------------------------- the state (§6)


def test_the_state_machine_has_the_states_the_spec_names():
    """§6: PRE_OPEN -> WAIT -> IN_TRADE -> CLOSED, plus WAIT -> NO_TRADE."""
    assert {store.PRE_OPEN, store.WAIT, store.IN_TRADE, store.CLOSED,
            store.NO_TRADE} == {"PRE_OPEN", "WAIT", "IN_TRADE", "CLOSED",
                                "NO_TRADE"}


def test_an_unknown_state_is_refused():
    """A typo'd state written to disk would leave the day in a state nothing
    recognises, and the bot would neither trade nor close it."""
    with pytest.raises(ValueError, match="unknown state"):
        store.set_state(DAY, "WAITING", at("10:00"))


def test_no_state_means_the_day_has_not_started(db):
    assert store.state_for(DAY) is None


def test_setting_a_state_twice_is_not_an_error(db):
    """The scheduler may re-check a boundary it already acted on — a restart at
    10:31 finds WAIT already written. Failing there would lose the day."""
    store.set_state(DAY, store.WAIT, at("09:31"))
    store.set_state(DAY, store.WAIT, at("09:32"), "re-confirmed")
    s = store.state_for(DAY)
    assert s["state"] == store.WAIT
    assert s["updated_at"] == at("09:32").isoformat()
    assert s["detail"] == "re-confirmed"


def test_the_state_is_readable_after_the_connection_is_gone(db):
    """This is spec §10 test 7 in miniature: the state has to outlive the
    process that wrote it, or a restart cannot restore it."""
    store.set_state(DAY, store.IN_TRADE, at("10:05"), "PUT 737 @1.45")
    assert store.state_for(DAY)["state"] == store.IN_TRADE


def test_both_terminals_are_terminal(db):
    """CLOSED and NO_TRADE both end the day, because the levels are the opening
    range and it will not come back."""
    assert store.CLOSED in store.TERMINAL and store.NO_TRADE in store.TERMINAL
    assert store.IN_TRADE not in store.TERMINAL


# --------------------------------------------------------------- the log (§8)


def test_the_log_has_every_column_the_spec_lists(db):
    """§8 names sixteen columns. A missing one means a number the spec asks for
    was never recorded."""
    opened(db)
    row = store.trade_for(DAY)
    for col in store.COLUMNS:
        assert col in row, f"{col} is missing from the log"


def test_a_day_opens_with_its_levels_and_no_side(db):
    opened(db)
    row = store.trade_for(DAY)
    assert row["level_mode"] == "manual"
    assert row["put_level"] == 737.8 and row["call_level"] == 740.6
    assert row["side"] is None
    assert not store.traded_today(DAY)


def test_a_second_day_row_is_refused(db):
    """§10 test 7. The unique index is what makes a restart safe: the second
    process to open the day is told, not handed a second row."""
    opened(db)
    with pytest.raises(store.DayExists):
        opened(db)


def test_an_entry_can_be_recorded_only_once(db):
    opened(db)
    store.record_entry(DAY, "PUT", 737.0, at("10:05"), 1.45, 1.40, at("10:05"))
    assert store.traded_today(DAY) is True
    with pytest.raises(store.DayExists):
        store.record_entry(DAY, "PUT", 737.0, at("10:10"), 1.45, 1.40,
                           at("10:10"))
    # and the first entry is the one that survived
    row = store.trade_for(DAY)
    assert row["strike"] == 737.0 and row["entry_ask"] == 1.45


def test_an_exit_needs_something_to_close(db):
    opened(db)
    with pytest.raises(ValueError, match="no entry to close"):
        store.record_exit(DAY, at("11:00"), 1.60, 1.65, "target", 15.0, 10.0)


def test_the_exit_records_both_sides_and_the_reason(db):
    opened(db)
    store.record_entry(DAY, "PUT", 737.0, at("10:05"), 1.45, 1.40, at("10:05"))
    store.record_exit(DAY, at("11:00"), 1.60, 1.65, "target", 15.0, 10.3)
    row = store.trade_for(DAY)
    assert row["exit_reason"] == "target"
    assert row["exit_bid"] == 1.60 and row["exit_ask"] == 1.65
    assert row["pnl_usd"] == 15.0


def test_a_skip_is_logged_with_its_reason(db):
    """§5: "a skipped trigger is logged with its reason and does NOT count as
    the day's trade"."""
    store.log_skip(DAY, at("10:05"), "spread 0.15 > max 0.10", "PUT", 737.0)
    sk = store.skips_for(DAY)
    assert len(sk) == 1
    assert sk[0]["reason"].startswith("spread")
    # and a skip does not consume the day
    opened(db)
    assert store.traded_today(DAY) is False


def test_the_same_skip_is_not_written_five_times(db):
    """A scheduler that re-checks the same candle must not fill the log with
    duplicates and make one bad spread look like five."""
    for _ in range(5):
        store.log_skip(DAY, at("10:05"), "quote is 90s old", "PUT", 737.0)
    assert len(store.skips_for(DAY)) == 1


def test_a_different_reason_at_the_same_minute_is_a_different_skip(db):
    store.log_skip(DAY, at("10:05"), "spread 0.15", "PUT", 737.0)
    store.log_skip(DAY, at("10:05"), "cost $160 > max $150", "PUT", 737.0)
    assert len(store.skips_for(DAY)) == 2


def test_history_returns_closed_trades_newest_first(db):
    for i, day in enumerate(["2026-12-22", "2026-12-23", "2026-12-24"]):
        store.open_day(day, cfg(), {"put": 1, "call": 2}, at("09:31", day))
        store.record_entry(day, "PUT", 737.0, at("10:05", day), 1.45, 1.40,
                           at("10:05", day))
        store.record_exit(day, at("11:00", day), 1.60, 1.65, "target", 15.0,
                          10.0)
    # a day that never traded is not history
    store.open_day("2026-12-25", cfg(), {"put": 1, "call": 2}, at("09:31"))
    store.set_state("2026-12-25", store.NO_TRADE, at("11:30"))
    h = store.history()
    assert [r["date"] for r in h] == ["2026-12-24", "2026-12-23", "2026-12-22"]


# ------------------------------------------------------- the message claims


def test_a_message_is_claimed_once_and_only_the_winner_sends(db):
    """PLAN fires at 10:01 on a minute clock, so two ticks inside the minute
    must produce one message. The claim is taken BEFORE the message is built, or
    the work is done twice even when only one message goes out."""
    assert store.mark_sent(DAY, "PLAN", at("10:01")) is True
    assert store.mark_sent(DAY, "PLAN", at("10:01")) is False


def test_update_is_claimable_eight_times_a_day(db):
    """§7 wants an UPDATE every 30 minutes to 14:00. Keying the claim on
    (date, kind) alone would send the first and refuse the other seven."""
    slots = ["10:30", "11:00", "11:30", "12:00", "12:30", "13:00", "13:30",
             "14:00"]
    assert all(store.mark_sent(DAY, "UPDATE", at(s), slot=s) for s in slots)
    # and the same slot twice is still one message
    assert store.mark_sent(DAY, "UPDATE", at("10:30"), slot="10:30") is False


def test_two_different_messages_do_not_block_each_other(db):
    store.mark_sent(DAY, "PLAN", at("10:01"))
    assert store.mark_sent(DAY, "SUMMARY", at("14:05")) is True


# ------------------------------------------------------------- paper fills


def test_buying_pays_the_ask():
    """The price a real buyer pays. A mid fill would report an edge that only
    exists on paper."""
    q = paper.buy_quote({"bid": 1.40, "ask": 1.45, "strike": 737.0})
    assert q["fill"] == 1.45
    assert q["cost_usd"] == 145.0


def test_selling_receives_the_bid():
    assert paper.sell_quote({"bid": 1.60, "ask": 1.65})["fill"] == 1.60


def test_a_quote_with_no_ask_cannot_be_filled():
    """A missing ask is a data gap, not a price. Estimating one turns a gap
    into a profit."""
    with pytest.raises(paper.NoFill):
        paper.buy_quote({"bid": 1.40})
    with pytest.raises(paper.NoFill):
        paper.sell_quote({"ask": 1.65})


def test_the_position_is_booked_at_the_price_paid():
    """The -30% premium stop is measured from here. Booking the mid would put
    the stop 3% out of place on a wide contract."""
    p = paper.position_after_buy({"bid": 1.40, "ask": 1.45, "strike": 737.0},
                                 "PUT", 737.8, 1)
    assert p["entry"] == 1.45
    assert p["side"] == "PUT" and p["level"] == 737.8


def test_a_round_trip_that_lost_money_reports_a_loss():
    """Bought the ask at 1.50, sold the bid at 1.45: down $5 on one contract
    even though the mid never moved. This is the trade worth recording."""
    pos = paper.position_after_buy({"bid": 1.45, "ask": 1.50, "strike": 737.0},
                                   "PUT", 737.8, 1)
    s = paper.settle(pos, {"bid": 1.45, "ask": 1.50})
    assert s["pnl_usd"] == -5.0
    assert s["entry"] == 1.50 and s["exit"] == 1.45


def test_the_open_mark_is_the_bid_not_the_mid():
    pos = {"entry": 1.50, "contracts": 1, "side": "PUT", "level": 737.8}
    assert paper.mark(pos, {"bid": 1.44, "ask": 1.50}) == -6.0
    # no bid means no mark, rather than a mark at the ask
    assert paper.mark(pos, {"ask": 1.50}) is None


def test_contracts_scale_the_fill_cost():
    assert paper.buy_quote({"bid": 1.40, "ask": 1.45}, contracts=2)["cost_usd"] == 290.0


def test_settle_scales_the_pl_by_contracts():
    """Two contracts at -0.05 a point is -$10, not -$5. A settle that ignored
    the count would halve every loss and double every gain on a multi-contract
    day."""
    pos = paper.position_after_buy({"bid": 1.45, "ask": 1.50, "strike": 737.0},
                                   "PUT", 737.8, 2)
    assert paper.settle(pos, {"bid": 1.45, "ask": 1.50})["pnl_usd"] == -10.0
    # and the count can be overridden without disturbing the position
    assert paper.settle(pos, {"bid": 1.45}, contracts=1)["pnl_usd"] == -5.0


def test_the_position_remembers_its_strike():
    """§8 logs the strike. Without it the trade cannot be looked up in a chain
    after the fact, and "which contract was this" is unanswerable."""
    p = paper.position_after_buy({"bid": 1.40, "ask": 1.45, "strike": 737.0},
                                 "PUT", 737.8, 1)
    assert p["strike"] == 737.0