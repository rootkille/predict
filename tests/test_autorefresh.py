"""Auto-refresh scheduler — the system's heartbeat: session guard, slot grid,
double-fire dedup (slot coverage + atomic claim), and failure retry.

The scheduling layer shipped without tests; these pin the behaviour the 30-min
cadence depends on: exactly one record per symbol per slot, half-day/holiday
awareness, and a failed analyze retried instead of voiding the slot.
"""
import json
import os
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from predict import autorefresh, config

ET = ZoneInfo("America/New_York")


@pytest.fixture
def datadir(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    autorefresh._alerted.clear()
    return tmp_path


# ---------------------------------------------------------------- session guard

def test_in_session_half_day_holidays_and_weekends():
    half = datetime(2026, 12, 24, tzinfo=ET)  # Thu, 13:00 ET close
    assert autorefresh.in_session(half.replace(hour=9, minute=30))
    assert autorefresh.in_session(half.replace(hour=12, minute=59))
    assert not autorefresh.in_session(half.replace(hour=13, minute=0))  # half-day close
    assert not autorefresh.in_session(half.replace(hour=9, minute=29))  # pre-open
    assert not autorefresh.in_session(datetime(2026, 12, 25, 10, 0, tzinfo=ET))  # Christmas
    assert not autorefresh.in_session(datetime(2026, 12, 26, 10, 0, tzinfo=ET))  # Saturday
    full = datetime(2026, 12, 28, tzinfo=ET)  # Mon, regular session
    assert autorefresh.in_session(full.replace(hour=15, minute=30))
    assert not autorefresh.in_session(full.replace(hour=16, minute=0))  # 16:00 close


def test_slot_start_on_30min_grid():
    t = datetime(2026, 12, 24, 12, 29, 59, tzinfo=ET)
    assert autorefresh.slot_start(t) == datetime(2026, 12, 24, 12, 0, tzinfo=ET)
    assert autorefresh.slot_key(t.replace(minute=30)) == "20261224T1230"


# ---------------------------------------------------------------- slot coverage

def test_slot_covered_needs_fresh_mtime_and_matching_horizon(datadir):
    ss = datetime(2026, 12, 24, 12, 30, tzinfo=ET)
    # a record from the previous slot does not cover this one
    stale = datadir / "^XSP_20261224_120500.json"
    stale.write_text(json.dumps({"horizon_input": "30m"}))
    os.utime(stale, (ss.timestamp() - 120,) * 2)
    assert not autorefresh.slot_covered("^XSP", "30m", ss)
    # a record written inside the slot with a matching horizon covers it
    fresh = datadir / "^XSP_20261224_123100.json"
    fresh.write_text(json.dumps({"horizon_input": "30m"}))
    os.utime(fresh, (ss.timestamp() + 60,) * 2)
    assert autorefresh.slot_covered("^XSP", "30m", ss)
    # a manual 'close' record must NOT cover the 30m slot
    assert not autorefresh.slot_covered("^XSP", "close", ss)


# ---------------------------------------------------------------- slot claim

def test_claim_slot_is_atomic_per_symbol_and_slot(datadir):
    assert autorefresh.claim_slot("^XSP", "20261224T1230")
    assert not autorefresh.claim_slot("^XSP", "20261224T1230")  # second scheduler loses
    assert autorefresh.claim_slot("^XSP", "20261224T1300")      # next slot is free
    assert autorefresh.claim_slot("SPY", "20261224T1230")       # other symbol is free


# ---------------------------------------------------------------- the tick

def _tick_env(monkeypatch, analyze_impl):
    from predict import analyze, telegram, watchlist
    monkeypatch.setattr(watchlist, "enabled",
                        lambda: [{"symbol": "^XSP", "horizon": "30m"}])
    monkeypatch.setattr(analyze, "analyze", analyze_impl)
    alerts = []
    monkeypatch.setattr(telegram, "send", lambda msg: alerts.append(msg) or True)
    monkeypatch.setattr(telegram, "fmt_system_alert", lambda t: t)
    return alerts


def test_run_due_retries_failed_slot_and_alerts_once(datadir, monkeypatch):
    calls = {"n": 0}

    def boom(symbol, horizon, trigger=None):
        calls["n"] += 1
        raise RuntimeError("llm down")

    alerts = _tick_env(monkeypatch, boom)
    now = datetime(2026, 12, 24, 12, 30, 10, tzinfo=ET)
    lines = autorefresh.run_due(now, source="app")
    assert any("FAILED" in l for l in lines) and len(alerts) == 1
    # the claim is released so the next tick retries — a transient failure
    # must not void the whole 30-min slot
    assert not autorefresh._lock_path("^XSP", "20261224T1230").exists()
    autorefresh.run_due(now + timedelta(seconds=30), source="app")
    assert calls["n"] == 2          # retried
    assert len(alerts) == 1         # but alerted once per slot, not per retry


def test_run_due_success_claims_slot_and_skips_second_tick(datadir, monkeypatch):
    calls = {"n": 0}

    def ok(symbol, horizon, trigger=None):
        calls["n"] += 1
        return {"prediction": {"point_prediction": 744.0, "direction": "up",
                               "prob_up": 0.62},
                "options_signal": {"action": "SKIP"}}

    _tick_env(monkeypatch, ok)
    now = datetime(2026, 12, 24, 12, 30, 10, tzinfo=ET)
    lines = autorefresh.run_due(now, source="app")
    assert any("744.0" in l and "[SKIP]" in l for l in lines)
    assert autorefresh._lock_path("^XSP", "20261224T1230").exists()
    # second tick in the same slot: no record on disk (analyze is mocked), but
    # the claim still blocks a double run
    autorefresh.run_due(now + timedelta(seconds=30), source="app")
    assert calls["n"] == 1


# ------------------------------------------------------------- the day call

def test_day_call_is_not_due_before_its_time_and_never_outside_session(datadir):
    """09:45 is a floor, not a slot: the opening auction's first fifteen minutes
    are noise, and the call has to be made with most of the session still ahead
    of it or features.is_day_horizon will not accept the record it produces."""
    day = datetime(2026, 12, 24, tzinfo=ET)
    for hh, mm, due in ((9, 30, False), (9, 44, False), (9, 45, True),
                        (12, 0, True), (12, 59, True)):
        assert autorefresh.day_call_due(day.replace(hour=hh, minute=mm)) is due, \
            f"{hh:02d}:{mm:02d}"
    # pre-market and after the bell: never, whatever the clock says
    assert autorefresh.day_call_due(day.replace(hour=8, minute=0)) is False
    assert autorefresh.day_call_due(day.replace(hour=13, minute=30)) is False
    # and a holiday is not a session
    hol = datetime(2026, 12, 25, 10, 0, tzinfo=ET)
    assert autorefresh.day_call_due(hol) is False


def test_day_call_runs_once_per_session_on_the_close_horizon(datadir, monkeypatch):
    """The daily call is the ONLY prediction that can open a trade, so it has to
    exist every session and exist exactly once. Before this job there was
    nothing producing one on a schedule — the watchlist ran '30m', and the
    paper book was being driven by slot calls."""
    horizons = []

    def ok(symbol, horizon, trigger=None):
        horizons.append((symbol, horizon))
        return {"prediction": {"direction": "up", "prob_up": 0.66},
                "features": {"horizon_sigma_pct": 0.72},
                "options_signal": {"action": "CALL", "is_day": True}}

    _tick_env(monkeypatch, ok)
    now = datetime(2026, 12, 24, 9, 45, 10, tzinfo=ET)
    lines = autorefresh.run_day_call(now, source="app")
    assert horizons == [("^XSP", "close")], "the day call must ask for the close"
    assert any("DAY CALL" in l and "0.66" in l for l in lines)
    # the claim is a DATE, so the rest of the session does not re-run it
    assert autorefresh._lock_path("^XSP", "20261224").exists()
    for later in ((10, 15), (11, 0), (12, 30)):
        assert autorefresh.run_day_call(
            now.replace(hour=later[0], minute=later[1])) == []
    assert horizons == [("^XSP", "close")]


def test_a_missed_day_call_still_fires_later_in_the_session(datadir, monkeypatch):
    """A server that was down at 09:45 must not lose the day. The window is a
    floor and the lock is the guard, so 10:15 still gets its call."""
    horizons = []

    def ok(symbol, horizon, trigger=None):
        horizons.append(horizon)
        return {"prediction": {"direction": "down", "prob_up": 0.31},
                "features": {}, "options_signal": {"action": "PUT"}}

    _tick_env(monkeypatch, ok)
    lines = autorefresh.run_day_call(
        datetime(2026, 12, 24, 10, 15, 0, tzinfo=ET), source="cron")
    assert horizons == ["close"] and any("DAY CALL" in l for l in lines)


def test_a_failed_day_call_releases_the_claim_and_alerts_once(datadir, monkeypatch):
    calls = {"n": 0}

    def boom(symbol, horizon, trigger=None):
        calls["n"] += 1
        raise RuntimeError("llm down")

    alerts = _tick_env(monkeypatch, boom)
    now = datetime(2026, 12, 24, 9, 45, 0, tzinfo=ET)
    lines = autorefresh.run_day_call(now, source="app")
    assert any("DAY CALL ^XSP FAILED" in l for l in lines) and len(alerts) == 1
    assert not autorefresh._lock_path("^XSP", "20261224").exists()
    autorefresh.run_day_call(now + timedelta(seconds=30), source="app")
    assert calls["n"] == 2          # retried
    assert len(alerts) == 1         # alerted once, not per retry


def test_the_day_call_key_cannot_collide_with_a_slot_key(datadir):
    """Both claim through the same lock namespace, so the day key must not be a
    string a 30-min slot also produces: a day claim would otherwise silence the
    tape's first slot of the session, or vice versa."""
    now = datetime(2026, 12, 24, 9, 45, tzinfo=ET)
    day = autorefresh.day_key(now)
    assert day == "20261224"
    assert day != autorefresh.slot_key(now)
    assert "T" not in day
